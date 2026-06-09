"""
milvus_util - Milvus 工具模块

提供 Milvus 客户端的加载和管理功能
"""

import os
import logging
from functools import lru_cache
from typing import Optional, List, Dict, Tuple

logger = logging.getLogger(__name__)

from pymilvus import MilvusClient
from pymilvus.client.abstract import AnnSearchRequest, WeightedRanker


# Milvus 连接配置
MILVUS_URL = os.getenv("MILVUS_URL", "http://localhost:19530")
MILVUS_TOKEN = os.getenv("MILVUS_TOKEN", "")


@lru_cache(maxsize=1)
def get_milvus_client(url: Optional[str] = None) -> MilvusClient:
    """
    获取 Milvus 客户端单例

    Args:
        url: Milvus 服务器地址，默认为环境变量 MILVUS_URL

    Returns:
        MilvusClient 实例
    """
    target_url = url or MILVUS_URL

    if MILVUS_TOKEN:
        return MilvusClient(uri=target_url, token=MILVUS_TOKEN)
    else:
        return MilvusClient(uri=target_url)


def normalize_sparse_vector(sparse_vector: dict) -> dict:
    """
    将稀疏向量转换为 Milvus 格式。

    Args:
        sparse_vector: 稀疏向量字典 {token_id: weight, ...}

    Returns:
        Milvus 格式的稀疏向量字典
    """
    if not sparse_vector:
        return {}

    return {int(k): v for k, v in sparse_vector.items()}

def build_hybrid_search_requests(
    dense_vector: List[float],
    sparse_vector: Dict[int, float],
    *,
    dense_search_params: Optional[Dict] = None,
    sparse_search_params: Optional[Dict] = None,
    filter_expr: Optional[str] = None,
    top_k: int = 5,
) -> List[AnnSearchRequest]:
    """构建混合检索的 ANN 搜索请求。"""
    # 默认参数
    if dense_search_params is None:
        dense_search_params = {"metric_type": "IP"}
    if sparse_search_params is None:
        sparse_search_params = {"metric_type": "IP"}
    
    # 稠密向量搜索请求
    dense_request = AnnSearchRequest(
        data=[dense_vector],
        anns_field="dense_vector",
        param=dense_search_params,
        expr=filter_expr,
        limit=top_k,
    )
    # 稀疏向量搜索请求
    sparse_request = AnnSearchRequest(
        data=[sparse_vector],
        anns_field="sparse_vector",
        param=sparse_search_params,
        expr=filter_expr,
        limit=top_k,
    )

    return [dense_request, sparse_request]


def execute_hybrid_search(
    client: MilvusClient,
    collection_name: str,
    search_requests: List[AnnSearchRequest],
    *,
    ranker_weights: Tuple[float, float] = (0.5, 0.5),
    normalize_score: bool = False,
    top_k: int = 5,
    output_fields: Optional[List[str]] = None,
) -> Optional[List]:
    """执行混合检索（稠密 + 稀疏加权融合）。"""
    if output_fields is None:
        output_fields = ["item_name"]
    try:
        # 创建加权融合器
        ranker = WeightedRanker(
            ranker_weights[0],  # 稠密权重
            ranker_weights[1],  # 稀疏权重
            norm_score=normalize_score,
        )
        # 执行混合搜索
        results = client.hybrid_search(
            collection_name=collection_name,
            reqs=search_requests,
            ranker=ranker,
            limit=top_k,
            output_fields=output_fields,
        )

        hit_count = len(results[0]) if results else 0
        logger.info(f"混合检索完成: collection={collection_name}, 命中={hit_count}")

        return results
    except Exception as e:
        logger.error(f"混合检索执行失败: {e}")
        return None




def query_by_item_name(
    client: MilvusClient,
    collection_name: str,
    item_name: str,
    output_fields: Optional[List[str]] = None,
) -> Optional[List]:
    """
    根据 item_name 查询记录。

    Args:
        client: Milvus 客户端
        collection_name: 集合名
        item_name: 商品名称
        output_fields: 要返回的字段列表

    Returns:
        匹配的记录列表，未找到返回空列表，查询失败返回 None
    """
    try:
        if output_fields is None:
            output_fields = ["pk", "item_name", "file_title"]
        results = client.query(
            collection_name=collection_name,
            filter=f'item_name == "{item_name}"',
            output_fields=output_fields,
            limit=1,
        )
        return results if results else []
    except Exception as e:
        logger.warning(f"按 item_name 查询失败: {e}")
        return None


def delete_by_item_name(client: MilvusClient, collection_name: str, item_name: str) -> bool:
    """
    根据 item_name 删除记录。

    Returns:
        True 删除成功（或未找到记录），False 失败
    """
    try:
        client.delete(
            collection_name=collection_name,
            filter=f'item_name == "{item_name}"',
        )
        return True
    except Exception as e:
        logger.warning(f"按 item_name 删除失败: {e}")
        return False


def test_connection() -> bool:
    """
    测试 Milvus 连接

    Returns:
        True 连接成功
        False 连接失败
    """
    try:
        client = get_milvus_client()
        collections = client.list_collections()
        print(f"✅ Milvus 连接成功！")
        print(f"   地址: {MILVUS_URL}")
        print(f"   集合数量: {len(collections)}")
        if collections:
            print(f"   集合列表: {collections}")
        return True
    except Exception as e:
        print(f"❌ Milvus 连接失败！")
        print(f"   地址: {MILVUS_URL}")
        print(f"   错误: {e}")
        return False


if __name__ == "__main__":
    test_connection()
