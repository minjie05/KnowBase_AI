import sys
sys.path.insert(0, "/Users/Minjie_1/Documents/AI/code/my_rag_202605")

import functools
import os
import torch

# 绕过 torch.load 的 CVE 安全限制
torch.load = functools.partial(torch.load, weights_only=False)

BGE_MODEL_NAME = os.getenv("BGE_M3_PATH", "/Users/Minjie_1/Documents/AI/code/my_rag_202605/models/BAAI/bge-m3")

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(BGE_MODEL_NAME, device="cpu")

result = model.encode(
    ["蓝牙耳机"],
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=False
)

print(f"返回类型: {type(result)}")
print(f"keys: {result.keys() if hasattr(result, 'keys') else 'N/A'}")
print(f"dense 类型: {type(result['dense'])}")
print(f"dense shape/dims: {result['dense'].shape if hasattr(result['dense'], 'shape') else getattr(result['dense'], '__len__', lambda: 'N/A')()}")
print(f"sparse 类型: {type(result['sparse'])}")
print(f"sparse 是 csr_matrix: {hasattr(result['sparse'], 'indptr')}")

# 尝试访问 dense[0]
try:
    dense_0 = result["dense"][0]
    print(f"dense[0] 类型: {type(dense_0)}, shape: {dense_0.shape}")
except Exception as e:
    print(f"dense[0] 访问失败: {e}")

# 尝试访问 sparse
try:
    sp = result["sparse"]
    print(f"sparse indptr: {sp.indptr}, shape: {sp.shape}")
    print(f"sparse[0] 范围: {sp.indptr[0]} ~ {sp.indptr[1]}")
except Exception as e:
    print(f"sparse 访问失败: {e}")
