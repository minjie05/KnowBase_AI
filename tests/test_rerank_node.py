import sys
sys.path.insert(0, '/Users/Minjie_1/Documents/AI/code/my_rag_202605/shopkeeper_brain')

from knowledge.processor.query_process.nodes.node7_rerank import RerankNode

state = {
    "rewritten_query": "如何给商品定价？",
    "rrf_chunks": [
        {"content": "定价策略是零售业务的核心。", "chunk_id": "1"},
        {"content": "商品定价需要考虑成本、竞争对手和消费者心理。", "chunk_id": "2"},
    ],
    "web_search_docs": [],
}

result = RerankNode().process(state)
print(result)
