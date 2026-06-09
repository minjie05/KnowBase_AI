from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from knowledge.processor.query_process.main_graph import QueryGraphState

from knowledge.processor.import_process.nodes.base import BaseNode


class SearchEmbeddingNode(BaseNode):
    """向量搜索节点。

    流程: 查询向量化 → 构建混合搜索请求 → 执行检索 → 返回结果
    """
    name = "search_embedding"

    # 检索参数
    SEARCH_TOP_K = 10        # 每路检索候选数
    RERANK_TOP_K = 5         # 融合后返回数
    RANKER_WEIGHTS = (0.5, 0.5)  # 稠密:稀疏权重
    OUTPUT_FIELDS = ["chunk_id", "content", "item_name"]

    def process(self, state: "QueryGraphState") -> "QueryGraphState":
        """执行向量搜索。

        Args:
            state: 需包含 rewritten_query 和 item_names。

        Returns:
            {"embedding_chunks": [...]} 搜索结果列表。
        """
        from knowledge.utils.embedding_util import generate_hybrid_embeddings
        from knowledge.utils.milvus_util import (
            get_milvus_client,
            build_hybrid_search_requests,
            execute_hybrid_search,
        )

        # 获取查询参数
        # 获取查询文本
        query = state.get("rewritten_query", "")
        # 获取商品名称（用于过滤）
        item_names = state.get("item_names")
        # 目标集合
        collection_name = "chunks"

        # Step 1: query向量化
        self.log_step("step_1", f"查询向量化: {query}")
        embeddings = generate_hybrid_embeddings([query])

        # Step 2: 构建过滤表达式
        filter_expr = self._build_filter_expr(item_names)
        self.log_step("step_2", f"过滤表达式: {filter_expr}")

        # Step 3: 构建混合搜索请求
        reqs = build_hybrid_search_requests(
            dense_vector=embeddings["dense"][0],
            sparse_vector=embeddings["sparse"][0],
            dense_search_params={"metric_type": "IP"},
            sparse_search_params={"metric_type": "IP"},
            filter_expr=filter_expr,
            top_k=self.SEARCH_TOP_K,
        )
        self.log_step("step_3", "构建混合搜索请求")

        # Step 4: 执行混合检索
        self.log_step("step_4", "执行混合搜索")
        res = execute_hybrid_search(
            client=get_milvus_client(),
            collection_name=collection_name,
            search_requests=reqs,
            ranker_weights=self.RANKER_WEIGHTS, # (0.5, 0.5)
            normalize_score=True,
            top_k=self.RERANK_TOP_K, # 5
            output_fields=self.OUTPUT_FIELDS,
        )

        # Step 5: 返回结果
        chunks = res[0] if res else []
        self.log_step("step_5", f"搜索完成，返回 {len(chunks)} 条结果")
        for i, chunk in enumerate(chunks, 1):
            self.logger.info(f"[search_embedding] 结果 {i}: {chunk}")

        return {"embedding_chunks": chunks}

    @staticmethod
    def _build_filter_expr(item_names: Optional[List[str]]) -> Optional[str]:
        """将商品名称列表转换为 Milvus 过滤表达式。"""

        # 检查item_names是否为空，如果为空返回None(不过滤)
        if not item_names:
            return None
        
        # 如果有值，构建item_name in [a, b] 这样的过滤表达式
        quoted = ", ".join(f'"{v}"' for v in item_names)
        return f"item_name in [{quoted}]"
