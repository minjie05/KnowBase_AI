"""
embedding_util - BGE-M3 向量化工具

提供 BGE-M3 模型的加载和管理功能
"""

import functools
import os
import torch
from typing import List, Dict, TypeAlias

# 绕过 torch.load 的 CVE 安全限制（必须在导入 FlagEmbedding 之前执行）
torch.load = functools.partial(torch.load, weights_only=False)

# BGE-M3 模型配置
BGE_MODEL_NAME = os.getenv("BGE_M3_PATH", "BAAI/bge-m3")
BGE_DEVICE = os.getenv("BGE_DEVICE", "cpu")

# 缓存模型实例，避免重复加载
_model_cache: "BGEM3FlagModel | None" = None


def get_bge_m3_model():
    """获取 BGEM3FlagModel 实例（带缓存）"""
    global _model_cache
    if _model_cache is None:
        from FlagEmbedding import BGEM3FlagModel

        _model_cache = BGEM3FlagModel(
            BGE_MODEL_NAME,
            use_fp16=False,  # CPU 环境关闭 fp16
            device=BGE_DEVICE,
        )
    return _model_cache


def generate_hybrid_embeddings(texts: List[str]) -> Dict[str, list]:
    """为一组文本生成混合嵌入（稠密向量 + 稀疏向量）"""

    model = get_bge_m3_model()

    output = model.encode(
        texts,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
        batch_size=len(texts),
    )

    return {
        "dense": output["dense_vecs"].tolist(),
        "sparse": _normalize_sparse_vectors(output["lexical_weights"]),
    }


def _normalize_sparse_vectors(lexical_weights: List[dict]) -> List[dict]:
    """对稀疏向量做 L2 归一化"""
    import numpy as np

    normalized = []
    for sparse_vec in lexical_weights:
        if not sparse_vec:
            normalized.append({})
            continue

        values = np.array(list(sparse_vec.values()), dtype=np.float64)
        l2_norm = np.linalg.norm(values)
        if l2_norm < 1e-9:
            normalized.append(sparse_vec)
            continue

        normalized_values = values / l2_norm
        normalized.append(dict(zip(sparse_vec.keys(), normalized_values.tolist())))

    return normalized
