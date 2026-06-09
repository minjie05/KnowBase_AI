from typing import List, Dict, Any, TYPE_CHECKING
import os
import json

if TYPE_CHECKING:
    from knowledge.processor.query_process.main_graph import QueryGraphState

from knowledge.processor.import_process.nodes.base import BaseNode
from knowledge.prompts.prompt import ITEM_NAME_EXTRACT_TEMPLATE
from langchain_core.messages import SystemMessage, HumanMessage


class ItemNameConfirmNode(BaseNode):
    """商品名称确认节点。

    流程: 获取历史 → LLM提取商品名 → 向量匹配 → 评分对齐 → 更新状态 → 写入历史
    """

    name = "item_name_confirm"

    # 对齐阈值
    HIGH_CONFIDENCE_THRESHOLD = 0.63  # 高置信阈值
    MID_CONFIDENCE_THRESHOLD = 0.6    # 中置信阈值
    MAX_OPTIONS = 5                    # 最大候选数

    # ================================================================== #
    #                           主流程                                     #
    # ================================================================== #
    def process(self, state: "QueryGraphState") -> "QueryGraphState":
        session_id = state["session_id"]
        query = state.get("original_query", "")

        self.logger.info(f"[item_name_confirm] 开始处理 | session_id={session_id} | query={query}")

        # 1. 获取历史记录
        history = self._get_history(session_id)
        self.logger.info(f"[item_name_confirm] 获取历史记录 {len(history)} 条")

        # 1.1 保存用户问题（获取 message_id）
        message_id = self._save_message(
            session_id, "user", query,
            item_names=state.get("item_names", [])
        )
        self.logger.info(f"[item_name_confirm] 保存用户消息 message_id={message_id}")

        # 2. LLM 提取商品名称
        self.logger.info("[item_name_confirm] 调用 LLM 提取商品名称...")
        extract_res = self._extract_item_names(query, history)
        item_names = extract_res.get("item_names", [])
        rewritten_query = extract_res.get("rewritten_query", query)
        self.logger.info(f"[item_name_confirm] LLM 提取结果: item_names={item_names}")

        # 3. 向量匹配 + 评分对齐
        if item_names:
            self.logger.info(f"[item_name_confirm] 向量匹配 + 评分对齐...")
            align_result = self._match_and_align(item_names)
            self.logger.info(f"[item_name_confirm] 对齐结果: confirmed={align_result.get('confirmed_item_names')} options={align_result.get('options')}")
        else:
            align_result = {}
            self.logger.info("[item_name_confirm] 无提取商品名，跳过向量匹配")

        # 4. 更新状态
        state = self._update_state(state, align_result, rewritten_query, history)
        self.logger.info(f"[item_name_confirm] 状态更新完成 | item_names={state.get('item_names')} | answer={'有' if state.get('answer') else '无'}")

        # 5. 写入历史
        self._write_history(state, session_id, rewritten_query, message_id)
        self.logger.info("[item_name_confirm] 历史写入完成")

        state["history"] = history
        self.logger.info("[item_name_confirm] 处理完成")

        return state

    # ================================================================== #
    #                      历史记录操作                                     #
    # ================================================================== #
    def _get_history(self, session_id: str, limit: int = 10) -> List[Dict]:
        """获取历史对话"""
        from knowledge.utils.mongo_history_uitl import get_recent_messages
        try:
            return get_recent_messages(session_id, limit=limit)
        except Exception as e:
            self.logger.warning(f"获取历史记录失败: {e}")
            return []
    
    def _save_message(
            self, session_id: str, role: str, text: str,
            rewritten_query: str = "", item_names: List[str] = None,
            message_id: str = "",
    ) -> str:
        """
            保存用户问题：

            1. 构建消息文档（session_id, role="user", text=query）
            2. 插入 MongoDB，获取自动生成的 _id
            3. 返回 message_id 字符串
        
        """
        from knowledge.utils.mongo_history_uitl import save_chat_message
        
        
        try:
            return save_chat_message(
                session_id=session_id,
                role=role,
                text=text,
                rewritten_query=rewritten_query,
                item_names=item_names or [],
                **({"message_id": message_id} if message_id else {}),
            )
        except Exception as e:
            self.logger.warning(f"保存消息失败: {e}")
            return ""
    
    # ================================================================== #
    #                      LLM 提取商品名称                                #
    # ================================================================== #
    def _extract_item_names(self, query: str, history: List[Dict]) -> Dict[str, Any]:
        """使用 LLM 从查询和历史中提取商品名称。

        Returns:
            {"item_names": [...], "rewritten_query": "..."}
        """
        from knowledge.utils.llm_util import get_llm_client

        # 1. 获取 LLM 客户端
        client = get_llm_client(os.getenv("ITEM_MODEL"), json_mode=True)

        # 2. 构建历史对话文本
        history_text = "".join(
            f"{msg.get('role', 'unknown')}: {msg.get('text', '')}\n"
            for msg in history
        )

        # 3. 组装提示词
        prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(
            history_text=history_text, query=query
        )

        try:
            # 4. 调用 LLM
            response = client.invoke([
                SystemMessage(content="你是一个专业的客服助手，擅长理解用户意图和提取关键信息。"),
                HumanMessage(content=prompt),
            ])

            # 5. 清洗空格
            content = response.content.strip()

            # 6. 清洗代码块围栏
            if content.startswith("```"):
                content = content.split("```")[1].removeprefix("json").strip()

            # 7. 解析 JSON
            result = json.loads(content)
            result.setdefault("item_names", [])
            result.setdefault("rewritten_query", query)
            result["item_names"] = [n.strip() for n in result["item_names"]]
            return result
        except Exception as e:
            self.logger.error(f"LLM 提取商品名称失败: {e}")
            return {"item_names": [], "rewritten_query": query}
    
    # ================================================================== #
    #                  向量匹配 + 评分对齐                                  #
    # ================================================================== #
    def _match_and_align(self, item_names: List[str]) -> Dict[str, Any]:
        """向量检索 + 评分对齐。

        Returns:
            {"confirmed_item_names": [...], "options": [...]}
        """
        # 1. 向量检索
        query_results = self._vector_search(item_names)

        # 2. 评分对齐
        return self._align_by_score(query_results)

    def _vector_search(self, item_names: List[str]) -> List[Dict[str, Any]]:
        """将LLM提取的候选商品名与Milvus中的商品名集合进行向量匹配"""
        from knowledge.utils.embedding_util import generate_hybrid_embeddings
        from knowledge.utils.milvus_util import (
            get_milvus_client,
            build_hybrid_search_requests,
            execute_hybrid_search,
        )

        # 1. 获取 Milvus 客户端
        client = get_milvus_client()
        if not client:
            self.logger.error("无法连接到 Milvus")
            return []
        
        # 2. 集合名称
        collection_name = "item_name_collection_test"
        self.logger.info(f"[*] 连接 Milvus 成功，集合={collection_name}")

        # 3. 生成混合向量
        embeddings = generate_hybrid_embeddings(item_names)
        results = []

        # 4. 遍历每个候选商品名
        for i, name in enumerate(item_names):
            self.logger.info(f"[*] 向量检索商品: {name}")
            try:
                # 4.1 构建混合检索请求
                reqs = build_hybrid_search_requests(
                    dense_vector=embeddings["dense"][i],
                    sparse_vector=embeddings["sparse"][i],
                    top_k=self.MAX_OPTIONS,
                )

                # 4.2 执行混合检索
                search_res = execute_hybrid_search(
                    client=client,
                    collection_name=collection_name,
                    search_requests=reqs,
                    ranker_weights=(0.5, 0.5),
                    top_k=self.MAX_OPTIONS,
                    normalize_score=True,
                    output_fields=["item_name"],
                )

                # 4.3 整理匹配结果
                matches = [
                    {"item_name": hit["entity"]["item_name"], "score": hit["distance"]}
                    for hit in (search_res[0] if search_res else [])
                ]
                self.logger.info(f"[*] 检索到 {len(matches)} 条匹配: {matches}")

                results.append({"extracted_name": name, "matches": matches})
            except Exception as e:
                self.logger.error(f"查询商品名称 {name} 失败: {e}")
        
        return results
    
    def _align_by_score(self, query_results: List[Dict]) -> Dict[str, Any]:
        """
        评分对齐

        根据评分对齐商品名称。

        规则:
            - score > 0.63 且唯一 → 直接确认
            - score > 0.63 且多条 → 优先取与提取名完全匹配的，否则取最高分
            - 0.6 ≤ score < 0.63 → 作为候选选项
            - score < 0.6 → 忽略
        """
        confirmed: List[str] = []
        options: List[str] = []

        for res in query_results:
            extracted = (res.get("extracted_name") or "").strip()

            # 按分数降序排序
            matches = sorted(
                res.get("matches") or [],
                key=lambda m: m.get("score", 0),
                reverse=True,
            )

            if not matches:
                continue
            
            self.logger.info(f"[*] 评分对齐 | 提取名={extracted} | 匹配列表={[{'name': m['item_name'], 'score': round(m['score'], 4)} for m in matches]}")
            
            # 划分分数区间
            high = [m for m in matches if m["score"] > self.HIGH_CONFIDENCE_THRESHOLD]
            mid = [m for m in matches if m["score"] >= self.MID_CONFIDENCE_THRESHOLD]

            if high:
                # 高置信: 优先精确匹配，否则取最高分
                exact = next(
                    (m for m in high if m["item_name"].strip() == extracted),
                    None
                )
                chosen = exact or high[0]
                confirmed.append(chosen["item_name"])
                self.logger.info(f"[*] 高置信确认: {chosen['item_name']} (score={round(chosen['score'], 4)})")
            elif mid:
                # 中置信: 作为候选选项
                options.extend(m["item_name"] for m in mid[:self.MAX_OPTIONS])
                self.logger.info(f"[*] 中置信候选: {[m['item_name'] for m in mid[:self.MAX_OPTIONS]]}")
        
        return {
            "confirmed_item_names": confirmed,
            "options": options[:self.MAX_OPTIONS],
        }
    
    # ================================================================== #
    #                      状态更新 & 历史写入                              #
    # ================================================================== #
    def _update_state(
            self, state: "QueryGraphState", align_result: Dict,
            rewritten_query: str, history: List[Dict],
    ) -> "QueryGraphState":
        """更新状态"""
        confirmed = align_result.get("confirmed_item_names", [])
        options = align_result.get("options", [])

        if confirmed:
            # 确认成功：回填历史，更新状态
            self._backfill_history_item_names(history, confirmed)
            state["item_names"] = confirmed
            state["rewritten_query"] = rewritten_query
        
        elif options:
            # 有候选：需要用户选择
            state["answer"] = f"我不确定您指的是哪款产品。您是在询问以下产品吗：{'、'.join(options)}？"
        
        else:
            # 无匹配：设置无法识别提示
            state["answer"] = "抱歉，我无法识别您询问的具体产品名称，请提供更准确的产品名称或型号。"

        return state
    
    def _backfill_history_item_names(self, history: List[Dict], item_names: List[str]):
        """将确认的商品名称回填到没有商品名的历史记录。"""
        from knowledge.utils.mongo_history_uitl import update_message_item_names

        # 1. 筛选需要更新的记录：找出item_names为空的历史消息
        ids_to_update = [
            msg["_id"] for msg in history if not msg.get("item_names")
        ]
        if not ids_to_update:
            return

        # 2. 更新内存中的 history 对象：直接修改列表对象
        for msg in history:
            if not msg.get("item_names"):
                msg["item_names"] = item_names
        
        # 3. 批量更新 MongoDB：使用update_many一次更新所有记录
        try:
            update_message_item_names(ids_to_update, item_names)
        except Exception as e:
            self.logger.warning(f"回填历史商品名称失败: {e}")
    
    def _write_history(
            self, state: "QueryGraphState", session_id: str,
            rewritten_query: str, message_id: str,
    ):
        """将本轮对话写入历史（用户问题 + 助手回复）。"""
        query = (state.get("original_query") or "").strip()
        answer = (state.get("answer") or "").strip()
        item_names = state.get("item_names") or []

        # 更新用户问题消息
        if query:
            self._save_message(
                session_id,
                "user",
                query,
                rewritten_query=rewritten_query,
                item_names=item_names,
                message_id=message_id,
            )
        # 写入助手回复
        if answer:
            self._save_message(
                session_id,
                "assistant",
                answer,
                item_names=item_names,
            )