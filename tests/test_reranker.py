import sys
sys.path.insert(0, '/Users/Minjie_1/Documents/AI/code/my_rag_202605/shopkeeper_brain')
print('1', flush=True)

import time
print('2', flush=True)

from sentence_transformers import CrossEncoder
print('3', flush=True)

from knowledge.utils.reranker_uitl import get_reranker_model
print('4', flush=True)

print('开始加载...', flush=True)
t0 = time.time()
model = get_reranker_model()
print(f'加载完成, 耗时 {time.time()-t0:.2f}s', flush=True)

# 测试 rerank
query = "如何给商品定价？"
docs = [
    "定价策略是零售业务的核心。",
    "今天天气不错。",
    "商品定价需要考虑成本、竞争对手和消费者心理。",
    "苹果是一种水果。",
]
pairs = [[query, doc] for doc in docs]
pairs = [[query, doc] for doc in docs]
scores = model.predict(pairs)
print(f'Rerank 结果: {scores}', flush=True)
