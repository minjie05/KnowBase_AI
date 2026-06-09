import os
import time
from pathlib import Path

_env_path = Path(__file__).resolve().parents[2] / "knowledge" / ".env"
from dotenv import load_dotenv
load_dotenv(_env_path, override=True)

from sentence_transformers import CrossEncoder

_reranker_model = None


def get_reranker_model():
    """获取 Reranker 模型（单例模式）。"""
    global _reranker_model
    if _reranker_model is None:
        t0 = time.time()
        model_path = os.getenv("BGE_RERANKER_LARGE")
        device = os.getenv("BGE_RERANKER_DEVICE", "cpu")
        print(f"[Reranker] 开始加载模型: {model_path}, device={device}")
        _reranker_model = CrossEncoder(
            model_name=model_path,
            max_length=512,
            device=device,
        )
        print(f"[Reranker] 模型加载完成, 耗时 {time.time()-t0:.2f}s")
    return _reranker_model
