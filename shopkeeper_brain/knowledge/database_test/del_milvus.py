from pymilvus import MilvusClient
client = MilvusClient(uri='http://localhost:19530')
collections = client.list_collections()
print('当前集合:', collections)
if 'item_name_collection_test' in collections:
    client.drop_collection('item_name_collection_test')
    print('✅ 已删除 item_name_collection_test')
else:
    print('⚠️ 集合不存在')