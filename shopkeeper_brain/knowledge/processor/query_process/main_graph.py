"""查询流程主图

编排 8 个节点的执行顺序与条件路由：
1. item_name_confirm  → 商品名确认 + 查询改写
2. search_embedding    → 普通向量搜索
3. search_embedding_hyde → HyDE 向量搜索
4. query_kg            → 知识图谱查询
5. web_search_mcp      → 联网搜索
6. rrf_node            → 三路结果 RRF 融合
7. rerank              → 重排序 + 断崖截断
8. answer_output       → 组装提示词 → LLM → 输出答案
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph

from typing import Dict, Any, TypeAlias

QueryGraphState: TypeAlias = Dict[str, Any]


# =============================================================================
# 路由函数
# =============================================================================

def route_after_item_confirm(state: QueryGraphState) -> str:
    """商品确认后路由：已有 answer（商品选择提示）则直接生成答案，否则进入搜索链。"""
    if state.get("answer"):
        return "answer_output"
    return "search_embedding"


def route_after_rerank(state: QueryGraphState) -> str:
    """重排序后固定进入答案生成。"""
    return "answer_output"


# =============================================================================
# 图构建
# =============================================================================

def create_query_graph() -> CompiledStateGraph:
    # 1. 导入所有节点（延迟导入避免循环依赖）
    from knowledge.processor.query_process.nodes.node1_item_name_confirm import ItemNameConfirmNode
    from knowledge.processor.query_process.nodes.node2_search_embedding import SearchEmbeddingNode
    from knowledge.processor.query_process.nodes.node3_search_embedding_hyde import SearchEmbeddingHydeNode
    from knowledge.processor.query_process.nodes.node4_query_kg import KnowledgeGraphSearchNode
    from knowledge.processor.query_process.nodes.node5_web_search_mcp import WebSearchMcpNode
    from knowledge.processor.query_process.nodes.node6_rrf_node import RrfNode
    from knowledge.processor.query_process.nodes.node7_rerank import RerankNode
    from knowledge.processor.query_process.nodes.node8_answer_output import AnswerOutputNode

    # 2. 创建空白画布
    workflow = StateGraph(QueryGraphState)

    # 3. 注册所有节点
    nodes = {
        "item_name_confirm": ItemNameConfirmNode(),
        "search_embedding": SearchEmbeddingNode(),
        "search_embedding_hyde": SearchEmbeddingHydeNode(),
        "query_kg": KnowledgeGraphSearchNode(),
        "web_search_mcp": WebSearchMcpNode(),
        "rrf_node": RrfNode(),
        "rerank": RerankNode(),
        "answer_output": AnswerOutputNode(),
    }
    for name, node in nodes.items():
        workflow.add_node(name, node)

    # 4. 设置入口点
    workflow.set_entry_point("item_name_confirm")

    # 5. 顺序边（搜索链）
    workflow.add_edge("item_name_confirm", "search_embedding")
    workflow.add_edge("search_embedding", "search_embedding_hyde")
    workflow.add_edge("search_embedding_hyde", "query_kg")
    workflow.add_edge("query_kg", "web_search_mcp")

    # 6. RRF 融合
    workflow.add_edge("web_search_mcp", "rrf_node")

    # 7. 重排序
    workflow.add_edge("rrf_node", "rerank")

    # 8. 条件路由
    #    item_name_confirm: 有 answer → answer_output（跳过搜索链），否则 → search_embedding
    workflow.add_conditional_edges(
        "item_name_confirm",
        route_after_item_confirm,
        {
            "answer_output": "answer_output",
            "search_embedding": "search_embedding",
        },
    )
    #    rerank: 固定进入 answer_output
    workflow.add_edge("rerank", "answer_output")

    # 9. answer_output 是终点
    workflow.add_edge("answer_output", END)

    # 10. 编译
    return workflow.compile()


query_app = create_query_graph()


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    print("=" * 60)
    print("开始测试: 查询流程主图 (main_graph)")
    print("=" * 60)

    # ---- 测试场景 1：商品名明确，走完整 pipeline ----
    print("\n【场景 1】: 商品名明确，走完整 pipeline")
    print("-" * 60)

    mock_state_1 = {
        "original_query": "RS-12 数字万用表如何测量直流电压？",
        "session_id": "test_session_main_graph",
        "task_id": "test_task_001",
        "is_stream": False,
    }

    print(f"  查询: {mock_state_1['original_query']}")
    print(f"  session_id: {mock_state_1['session_id']}")
    print(f"  is_stream: {mock_state_1['is_stream']}")

    result_1 = query_app.invoke(mock_state_1)

    print(f"\n  【结果】:")
    print(f"  商品名: {result_1.get('item_names')}")
    print(f"  重写查询: {result_1.get('rewritten_query')}")
    print(f"  向量检索结果数量: {len(result_1.get('embedding_chunks', []))}")
    print(f"  HyDE 结果数量: {len(result_1.get('hyde_embedding_chunks', []))}")
    print(f"  KG 实体数: {len(result_1.get('kg_entities', []))}")
    print(f"  Web 搜索数量: {len(result_1.get('web_search_docs', []))}")
    print(f"  RRF 结果数量: {len(result_1.get('rrf_chunks', []))}")
    print(f"  重排序结果数量: {len(result_1.get('reranked_docs', []))}")
    answer_1 = result_1.get("answer", "")
    print(f"  答案: {answer_1[:200]}..." if len(answer_1) > 200 else f"  答案: {answer_1}")

    # ---- 测试场景 2：商品名模糊，被拦截返回选项 ----
    print("\n\n【场景 2】: 商品名模糊，被拦截返回选项")
    print("-" * 60)

    mock_state_2 = {
        "original_query": "万用表怎么测电压？",
        "session_id": "test_session_main_graph",
        "task_id": "test_task_002",
        "is_stream": False,
    }

    print(f"  查询: {mock_state_2['original_query']}")

    result_2 = query_app.invoke(mock_state_2)

    print(f"\n  【结果】:")
    print(f"  商品名: {result_2.get('item_names')}")
    answer_2 = result_2.get("answer", "")
    print(f"  答案: {answer_2}")

    print("\n" + "=" * 60)
    print("全部测试完成")
