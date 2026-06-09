import os
import urllib3
from minio import Minio

# MinIO 配置（支持环境变量覆盖）
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET_NAME = os.getenv("MINIO_BUCKET_NAME", "knowledge-base")
MINIO_TIMEOUT = int(os.getenv("MINIO_TIMEOUT_SECONDS", "10"))  # 连接超时（秒）

# 延迟初始化：仅创建客户端对象，不立即连接
try:
    # 通过自定义 HTTP 客户端设置超时
    http_client = urllib3.PoolManager(
        timeout=urllib3.Timeout(connect=MINIO_TIMEOUT, read=MINIO_TIMEOUT)
    )
    minio_client = Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=False,  # 本地开发不使用 HTTPS
        http_client=http_client,
    )
except Exception as e:
    print(f"MinIO client creation failed: {e}")
    minio_client = None


def get_minio_client():
    """获取 MinIO 客户端单例，并在首次使用时确保 Bucket 存在"""
    if minio_client is None:
        return None
    try:
        if not minio_client.bucket_exists(MINIO_BUCKET_NAME):
            minio_client.make_bucket(MINIO_BUCKET_NAME)
    except Exception as e:
        print(f"MinIO bucket check/create failed: {e}")
    return minio_client
