import os
from typing import Any, Optional


class ImportConfig(dict):
    """导入配置类"""

    DEFAULT_CHUNK_SIZE = 500
    DEFAULT_CHUNK_OVERLAP = 50
    DEFAULT_BATCH_SIZE = 10
    DEFAULT_EMBEDDING_BATCH_SIZE = 32
    DEFAULT_MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
    DEFAULT_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"}
    DEFAULT_REQUESTS_PER_MINUTE = 60
    DEFAULT_ITEM_NAME_CHUNK_K = 5
    DEFAULT_ITEM_MODEL = "gpt-4o-mini"
    DEFAULT_RERANK_MAX_TOPK = 10
    DEFAULT_RERANK_MIN_TOPK = 3
    DEFAULT_RERANK_GAP_ABS = 0.3
    DEFAULT_RERANK_GAP_RATIO = 0.5
    DEFAULT_MAX_CONTEXT_CHARS = 6000

    def __init__(
        self,
        max_file_size: int = DEFAULT_MAX_FILE_SIZE,
        supported_formats: Optional[list[str]] = None,
        output_dir: str = "./output",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        max_content_length: int = DEFAULT_CHUNK_SIZE,
        min_content_length: int = DEFAULT_CHUNK_SIZE // 5,
        batch_size: int = DEFAULT_BATCH_SIZE,
        embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
        enable_cache: bool = True,
        image_extensions: Optional[set] = None,
        requests_per_minute: int = DEFAULT_REQUESTS_PER_MINUTE,
        vl_model: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        openai_api_base: Optional[str] = None,
        minio_bucket: Optional[str] = None,
        minio_base_url: Optional[str] = None,
        item_name_chunk_k: int = DEFAULT_ITEM_NAME_CHUNK_K,
        item_model: str = DEFAULT_ITEM_MODEL,
        milvus_url: Optional[str] = None,
        item_name_collection: Optional[str] = None,
        entity_name_collection: Optional[str] = None,
        neo4j_database: str = "neo4j",
        rerank_max_topk: int = DEFAULT_RERANK_MAX_TOPK,
        rerank_min_topk: int = DEFAULT_RERANK_MIN_TOPK,
        rerank_gap_abs: float = DEFAULT_RERANK_GAP_ABS,
        rerank_gap_ratio: float = DEFAULT_RERANK_GAP_RATIO,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        **kwargs: Any
    ):
        super().__init__()
        self.max_file_size = max_file_size
        self.supported_formats = supported_formats or [".pdf", ".docx", ".txt", ".md"]
        self.output_dir = output_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_content_length = max_content_length
        self.min_content_length = min_content_length
        self.batch_size = batch_size
        self.embedding_batch_size = embedding_batch_size
        self.enable_cache = enable_cache
        self.image_extensions = image_extensions or self.DEFAULT_IMAGE_EXTENSIONS
        self.requests_per_minute = requests_per_minute
        self.vl_model = vl_model
        self.openai_api_key = openai_api_key
        self.openai_api_base = openai_api_base
        self.minio_bucket = minio_bucket
        self.minio_base_url = minio_base_url
        self.item_name_chunk_k = item_name_chunk_k
        self.item_model = item_model
        self.milvus_url = milvus_url
        self.item_name_collection = item_name_collection
        self.entity_name_collection = entity_name_collection
        self.neo4j_database = neo4j_database
        self.rerank_max_topk = rerank_max_topk
        self.rerank_min_topk = rerank_min_topk
        self.rerank_gap_abs = rerank_gap_abs
        self.rerank_gap_ratio = rerank_gap_ratio
        self.max_context_chars = max_context_chars
        self.update(kwargs)

    def get_minio_base_url(self) -> str:
        return self.minio_base_url or ""

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def get_config(key: str, default: Any = None) -> Any:
    """从环境变量或默认配置获取单个配置项"""
    import os
    config_map = {
        "CHUNK_SIZE": ("IMPORT_CHUNK_SIZE", int, 500),
        "CHUNK_OVERLAP": ("IMPORT_CHUNK_OVERLAP", int, 50),
        "BATCH_SIZE": ("IMPORT_BATCH_SIZE", int, 10),
        "OUTPUT_DIR": ("IMPORT_OUTPUT_DIR", str, "./output"),
        "MAX_FILE_SIZE": ("IMPORT_MAX_FILE_SIZE", int, 50 * 1024 * 1024),
    }

    if key in config_map:
        env_var, type_func, fallback = config_map[key]
        value = os.getenv(env_var)
        if value is not None:
            return type_func(value)
        return default if default is not None else fallback

    return default


_config_instance: Optional[ImportConfig] = None


def get_import_config() -> ImportConfig:
    """获取完整的导入配置单例"""
    global _config_instance
    if _config_instance is None:
        _config_instance = ImportConfig(
            minio_bucket=os.getenv("MINIO_BUCKET_NAME", "knowledge-base"),
            minio_base_url=os.getenv("MINIO_BASE_URL", ""),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_api_base=os.getenv("OPENAI_API_BASE"),
            vl_model=os.getenv("VL_MODEL"),
            item_name_chunk_k=int(os.getenv("ITEM_NAME_CHUNK_K", str(ImportConfig.DEFAULT_ITEM_NAME_CHUNK_K))),
            item_model=os.getenv("ITEM_MODEL", ImportConfig.DEFAULT_ITEM_MODEL),
            milvus_url=os.getenv("MILVUS_URL"),
            item_name_collection=os.getenv("ITEM_NAME_COLLECTION", "item_name_collection"),
            entity_name_collection=os.getenv("ENTITY_NAME_COLLECTION", "entity_name_collection"),
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
            rerank_max_topk=int(os.getenv("RERANK_MAX_TOPK", str(ImportConfig.DEFAULT_RERANK_MAX_TOPK))),
            rerank_min_topk=int(os.getenv("RERANK_MIN_TOPK", str(ImportConfig.DEFAULT_RERANK_MIN_TOPK))),
            rerank_gap_abs=float(os.getenv("RERANK_GAP_ABS", str(ImportConfig.DEFAULT_RERANK_GAP_ABS))),
            rerank_gap_ratio=float(os.getenv("RERANK_GAP_RATIO", str(ImportConfig.DEFAULT_RERANK_GAP_RATIO))),
        )
    return _config_instance
