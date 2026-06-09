from typing import List, Dict, Any, Optional
import logging
from pymongo import ASCENDING
from datetime import datetime
from knowledge.utils.mongo_util import get_history_mongo_tool


def get_recent_messages(session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    查询最近 N 条对话记录 (返回原始字典格式)
    逻辑：
    - 必须匹配 session_id

    :param session_id: 会话 ID
    :param limit: 条数限制
    :return: 记录列表 (按时间正序排列，方便直接喂给 LLM)
    """
    mongo_tool = get_history_mongo_tool()
    try:
        query = {"session_id": session_id}

        # 按时间倒序查最近 limit 条
        cursor = mongo_tool.chat_message.find(query).sort("ts", ASCENDING).limit(limit)
        messages = list(cursor)

        return messages
    except Exception as e:
        logging.error(f"Error getting recent messages: {e}")
        return []


def save_chat_message(
    session_id: str,
    role: str,
    text: str,
    rewritten_query: str = "",
    item_names: Optional[List[str]] = None,
    message_id: str = "",
) -> str:
    """
    保存聊天消息到 MongoDB

    :param session_id: 会话 ID
    :param role: 角色 (user/assistant)
    :param text: 消息文本
    :param rewritten_query: 重写后的查询
    :param item_names: 商品名称列表
    :param message_id: 消息 ID (更新时使用)
    :return: 消息 ID
    """
    mongo_tool = get_history_mongo_tool()
    try:
        doc = {
            "session_id": session_id,
            "role": role,
            "text": text,
            "rewritten_query": rewritten_query,
            "item_names": item_names or [],
            "ts": datetime.now(),
        }

        if message_id:
            # 更新现有消息
            from bson import ObjectId
            result = mongo_tool.chat_message.update_one(
                {"_id": ObjectId(message_id)},
                {"$set": doc}
            )
            return message_id if result.modified_count > 0 else message_id
        else:
            # 插入新消息
            result = mongo_tool.chat_message.insert_one(doc)
            return str(result.inserted_id)
    except Exception as e:
        logging.error(f"Error saving chat message: {e}")
        return ""


def update_message_item_names(message_ids: List[str], item_names: List[str]) -> bool:
    """批量更新消息的商品名称"""
    mongo_tool = get_history_mongo_tool()
    try:
        from bson import ObjectId
        object_ids = [ObjectId(mid) for mid in message_ids if mid]
        if not object_ids:
            return True

        result = mongo_tool.chat_message.update_many(
            {"_id": {"$in": object_ids}},
            {"$set": {"item_names": item_names}}
        )
        return result.modified_count > 0
    except Exception as e:
        logging.error(f"Error updating message item names: {e}")
        return False