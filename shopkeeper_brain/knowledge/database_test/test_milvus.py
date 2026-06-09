from pymilvus import MilvusClient

MILVUS_URL = "http://localhost:19530"

client = MilvusClient(uri=MILVUS_URL)
print(f"Milvus 连接成功: {MILVUS_URL}")

# 列出所有集合
collections = client.list_collections()
print(f"集合列表: {collections}")
