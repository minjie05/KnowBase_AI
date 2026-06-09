import os
from pymongo import MongoClient
from typing import Optional


_mongo_client: Optional[MongoClient] = None


def get_history_mongo_tool() -> MongoClient:
    """获取历史记录 MongoDB 客户端"""
    global _mongo_client
    
    if _mongo_client is None:
        mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
        db_name = os.getenv("MONGO_DB", "shopkeeper")
        _mongo_client = MongoClient(mongo_uri)[db_name]
    
    return _mongo_client
