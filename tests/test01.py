import os
# 下载模型用镜像地址，速度会快点
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# from modelscope import snapshot_download
from huggingface_hub import snapshot_download

# 下载bge-m3模型/ bge-reranker-large
snapshot_download(
    repo_id="BAAI/bge-reranker-large",
    local_dir="/Users/Minjie_1/Documents/AI/code/my_rag_202605/models/bge-reranker-large",
    local_dir_use_symlinks=False
)