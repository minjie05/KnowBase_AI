import sys
from pathlib import Path

# 将 shopkeeper_brain 加入 sys.path，使 knowledge.xxx 导入生效
shopkeeper_brain_root = Path(__file__).resolve().parents[2]
if str(shopkeeper_brain_root) not in sys.path:
    sys.path.insert(0, str(shopkeeper_brain_root))

from pymilvus import MilvusClient

# 连接 Milvus 服务器
client = MilvusClient(uri="http://localhost:19530")
# collection_name = "item_name_collection_test"
collection_name = "chunks"

# 查看集合中的数据
results = client.query(
    collection_name=collection_name,
    output_fields=["*"],
    limit=10,
)

print(f"results: {len(results)}")
print(f"item_name 值: {[r.get('item_name') for r in results]}")
# for r in results:
#     dense = r.get("dense_vector", [])
#     sparse = r.get("sparse_vector", {})
#     # print(f"ID: {r.get('pk')}, item_name: {r.get('item_name')}")
#     print(f"ID: {r.get('chunk_id')}, item_name: {r.get('item_name')}")
#     print(f"  稠密向量维度: {len(dense)}, 前5个: {dense[:5]}")
#     print(f"  稀疏向量非零元素数: {len(sparse)}, 前5个: {dict(list(sparse.items())[:5])}")