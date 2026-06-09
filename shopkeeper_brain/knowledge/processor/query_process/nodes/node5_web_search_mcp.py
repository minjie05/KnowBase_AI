from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

shopkeeper_brain_root = Path(__file__).resolve().parents[4]
if str(shopkeeper_brain_root) not in sys.path:
    sys.path.insert(0, str(shopkeeper_brain_root))

_dotenv_path = shopkeeper_brain_root / "knowledge" / ".env"
if _dotenv_path.exists():
    from dotenv import load_dotenv
    load_dotenv(_dotenv_path, override=True)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from knowledge.processor.query_process.main_graph import QueryGraphState

from knowledge.processor.import_process.nodes.base import BaseNode


class WebSearchMcpNode(BaseNode):
    """百炼联网搜索节点。

    通过标准 mcp.client 与百炼 WebSearch MCP 服务交互，
    获取网络搜索结果。
    """

    name = "web_search_mcp"

    # 百炼 MCP Streamable HTTP 端点
    BAILIAN_MCP_URL = "https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp"
    DEFAULT_TIMEOUT = 30.0

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """执行网络搜索。

        Args:
            state: 查询图状态，需包含 rewritten_query。

        Returns:
            更新后的状态，包含 web_search_docs 搜索结果。
        """
        self.log_step("step_1", "获取查询内容")
        query = state.get("rewritten_query", "")
        docs = []

        if not query:
            self.logger.warning("查询内容为空，跳过网络搜索")
            return {}

        self.log_step("step_2", f"执行百炼搜索: {query}")
        try:
            result = asyncio.run(self._mcp_call(query))
            if result:
                pages = result.get("pages") or []
                for item in pages:
                    snippet = (item.get("snippet") or "").strip()
                    url = (item.get("url") or "").strip()
                    title = (item.get("title") or "").strip()
                    if not snippet:
                        continue
                    docs.append({
                        "title": title,
                        "url": url,
                        "snippet": snippet
                    })
                self.log_step("step_3", f"搜索完成，返回 {len(docs)} 条结果")
        except Exception as e:
            self.logger.error(f"MCP 搜索失败: {e}")
            import traceback
            traceback.print_exc()

        if docs:
            return {"web_search_docs": docs}
        return {}

    async def _mcp_call(self, query: str) -> dict | None:
        """通过标准 mcp.client 调用百炼 MCP 搜索。

        Args:
            query: 搜索查询。

        Returns:
            搜索结果字典，包含 pages 列表。
        """
        import httpx
        from mcp.client.session import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            self.logger.error("未配置 OPENAI_API_KEY")
            return None

        mcp_url = os.environ.get(
            "MCP_DASHSCOPE_BASE_URL",
            self.BAILIAN_MCP_URL
        ).rstrip("/")
        # 强制使用 Streamable HTTP 端点，mcp.client.streamable_http 只支持 /mcp 协议
        if not mcp_url.endswith("/mcp"):
            mcp_url = mcp_url.rsplit("/sse", 1)[0] + "/mcp"

        # 在 AsyncClient 层面注入认证 header
        auth_header = api_key if api_key.startswith("Bearer ") else f"Bearer {api_key}"
        http_client = httpx.AsyncClient(
            headers={"Authorization": auth_header},
            timeout=httpx.Timeout(self.DEFAULT_TIMEOUT),
        )

        async with streamable_http_client(mcp_url, http_client=http_client) as (
            read_stream,
            write_stream,
            get_session_id,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(
                    "bailian_web_search",
                    arguments={"query": query, "count": 5}
                )
                # call_tool 返回 CallToolResult，内容在 content[0].text
                if result.content and hasattr(result.content[0], "text"):
                    return json.loads(result.content[0].text)
                return None


if __name__ == "__main__":
    from knowledge.processor.import_process.nodes.base import setup_logging
    setup_logging()

    print("=" * 60)
    print("开始测试: MCP 网络搜索节点 (WebSearchMcpNode)")
    print("=" * 60)

    test_query = "数字万用表怎么测电压？"

    initial_state = {
        "original_query": test_query,
        "rewritten_query": test_query
    }

    print("【输入状态】:")
    print(json.dumps(initial_state, ensure_ascii=False, indent=2))
    print("-" * 60)

    node_web_search_mcp = WebSearchMcpNode()
    final_state = node_web_search_mcp.process(initial_state)

    try:
        docs = final_state.get("web_search_docs", [])

        if not docs:
            print("\n搜索执行完成，但未返回任何结果。")
        else:
            print(f"\n执行完成！共搜索到 {len(docs)} 条相关内容:\n")

            for i, doc in enumerate(docs, 1):
                title = doc.get('title', '无标题')
                url = doc.get('url', '无链接')
                snippet = doc.get('snippet', '')

                print(f"[{i}] 标题: {title}")
                print(f"    链接: {url}")
                print(f"    摘要: {snippet[:100]}...")
                print("-" * 60)

    except Exception as e:
        print(f"\n执行失败: {e}")
        import traceback
        traceback.print_exc()
