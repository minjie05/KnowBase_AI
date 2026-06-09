from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from knowledge.processor.query_process.main_graph import QueryGraphState

from knowledge.processor.import_process.nodes.base import BaseNode

from knowledge.prompts.prompt import HYDE_PROMPT_TEMPLATE
from langchain_core.messages import HumanMessage


class SearchEmbeddingHydeNode(BaseNode):
    """HyDE 向量搜索节点。

    流程: LLM 生成假设文档 → 拼接原查询 → 向量化 → 混合检索
    """

    name = "search_embedding_hyde"

    # 检索参数
    SEARCH_TOP_K = 10
    RERANK_TOP_K = 5
    RANKER_WEIGHTS = (0.5, 0.5)
    OUTPUT_FIELDS = ["chunk_id", "content", "item_name"]

    # ================================================================== #
    #                           主流程                                     #
    # ================================================================== #
    def process(self, state: "QueryGraphState") -> "QueryGraphState":
        """执行 HyDE 向量搜索。

        Args:
            state: 需包含 rewritten_query（或 original_query）和 item_names。

        Returns:
            {"hyde_embedding_chunks": [...], "hyde_doc": "..."}
        """
        # 优先使用改写后的查询，回退到原始查询
        query = state.get("rewritten_query") or state.get("original_query", "")
        if not query:
            self.logger.error("未找到用户查询")
            return {}

        # 获取商品名称（用于过滤）
        item_names = state.get("item_names")
        try:
            # Step 1: 生成假设文档
            self.log_step("step_1", "生成假设性文档")
            hyde_doc = self._generate_hyde_doc(query)

            # Step 2-4: 拼接后向量化检索
            self.log_step("step_2", "执行混合搜索")
            chunks = self._search(query, hyde_doc, item_names)

            # Step 5: 返回结果
            self.log_step("step_3", f"搜索完成，返回 {len(chunks)} 条结果")
            for i, chunk in enumerate(chunks, 1):
                self.logger.info(f"[search_embedding_hyde] 结果 {i}: {chunk}")

            return {"hyde_embedding_chunks": chunks, "hyde_doc": hyde_doc}

        except Exception as e:
            self.logger.error(f"HyDE 搜索失败: {e}")
            return {}
    
    # ================================================================== #
    #                    假设文档生成                                       #
    # ================================================================== #
    def _generate_hyde_doc(self, query: str) -> str:
        """使用 LLM 根据用户查询生成假设性文档。"""
        from knowledge.tools.llm_utils import get_llm_client

        llm = get_llm_client()
        prompt = HYDE_PROMPT_TEMPLATE.format(query=query)
        return llm.invoke([HumanMessage(content=prompt)]).content

    # ================================================================== #
    #                      向量检索                                        #
    # ================================================================== #
    def _search(
            self, query: str, hyde_doc: str,
            item_names: Optional[List[str]] = None,
    ) -> List:
        """将查询与假设文档拼接后执行混合检索。"""
        from knowledge.utils.embedding_util import generate_hybrid_embeddings
        from knowledge.utils.milvus_utils import (
            get_milvus_client,
            build_hybrid_search_requests,
            execute_hybrid_search,
        )

        # 拼接文本
        combined_text = f"{query} {hyde_doc}"

        # 向量化
        embeddings = generate_hybrid_embeddings([combined_text])

        # 构建搜索请求
        reqs = build_hybrid_search_requests(
            dense_vector=embeddings["dense"][0],
            sparse_vector=embeddings["sparse"][0],
            filter_expr=self._build_filter_expr(item_names),
            top_k=self.SEARCH_TOP_K,
        )

        # 执行混合检索
        res = execute_hybrid_search(
            client=get_milvus_client(),
            collection_name="chunks",
            search_requests=reqs,
            ranker_weights=self.RANKER_WEIGHTS,
            top_k=self.RERANK_TOP_K,
            output_fields=self.OUTPUT_FIELDS,
        )

        return res[0] if res else []

    
    @staticmethod
    def _build_filter_expr(item_names: Optional[List[str]]) -> Optional[str]:
        """将商品名称列表转为 Milvus 过滤表达式。"""
        if not item_names:
            return None
        quoted = ", ".join(f'"{v}"' for v in item_names)
        return f"item_name in [{quoted}]"