"""
删除 Milvus 中的 item_name_collection_test 集合
"""
import sys
sys.path.insert(0, '/Users/Minjie_1/Documents/AI/code/my_rag_202605')

from shopkeeper_brain.knowledge.utils.milvus_util import get_milvus_client

def delete_collection():
    client = get_milvus_client()
    collection_name = "item_name_collection_test"
    
    try:
        # 先检查集合是否存在
        collections = client.list_collections()
        print(f"当前集合列表: {collections}")
        
        if collection_name in collections:
            client.drop_collection(collection_name)
            print(f"✅ 成功删除集合: {collection_name}")
        else:
            print(f"⚠️ 集合不存在: {collection_name}")
            
        # 验证删除结果
        remaining = client.list_collections()
        print(f"删除后集合列表: {remaining}")
        
    except Exception as e:
        print(f"❌ 删除失败: {e}")

if __name__ == "__main__":
    delete_collection()
