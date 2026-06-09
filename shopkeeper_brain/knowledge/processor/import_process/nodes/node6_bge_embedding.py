from typing import List, Dict, TypeAlias

import numpy as np

from knowledge.processor.import_process.nodes.base import BaseNode
from knowledge.processor.import_process.exceptions import EmbeddingError
from knowledge.processor.import_process.config import get_config
from knowledge.utils.embedding_util import get_bge_m3_model

ImportGraphState: TypeAlias = Dict[str, str | bool | list | dict | None]


def normalize_sparse_vector(sparse_vec):
    """
    对稀疏向量做 L2 归一化（仅处理非零维度，不影响零维度）

    :param sparse_vec: 原始稀疏向量（dict 格式：{维度: 数值}）
    :return: 归一化后的稀疏向量
    """
    if not sparse_vec:
        return sparse_vec

    values = np.array(list(sparse_vec.values()), dtype=np.float64)
    l2_norm = np.linalg.norm(values)
    if l2_norm < 1e-9:
        return sparse_vec

    normalized_values = values / l2_norm
    return dict(zip(sparse_vec.keys(), normalized_values))


class BgeEmbeddingNode(BaseNode):
    """
    BGE-M3 向量化节点

    为每个切片生成稠密向量和稀疏向量，
    用于后续的向量检索。
    """

    name = "bge_embedding"
    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        执行向量化

        Args:
            state: 图状态

        Returns:
            更新后的状态（chunks 中包含向量）
        """
        config = self.config

        # 1.获取切片
        chunks = state.get("chunks", [])
        if not isinstance(chunks, list) or not chunks:
            raise EmbeddingError("chunks 为空或无效", node_name=self.name)

        self.log_step("step_1", f"开始为 {len(chunks)} 个切片生成向量")

        # 2.初始化 BGE-M3
        try:
            bge_m3_ef = get_bge_m3_model()
        except Exception as e:
            raise EmbeddingError(f"初始化 BGE-M3 失败: {e}", node_name=self.name, cause=e)

        # 3.批量处理
        output_data = []
        batch_size = config.embedding_batch_size

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            batch_output = self._process_batch(bge_m3_ef, batch, i, len(chunks))
            # self.log_step("batch_output--->", f"{batch_output}")
            output_data.extend(batch_output)

        

        self.log_step("step_2", f"向量化完成，共 {len(output_data)} 个切片")
        state["chunks"] = output_data

        # 打印 state（调试用）
        # self.logger.info(f"state 内容: {state}")

        # 9.将处理结果写回state并返回
        return state
    
    def _process_batch(
            self,
            bge_m3_ef,
            batch: List[dict],
            start_idx: int,
            total: int
    ) -> List[dict]:
        """处理一个批次的切片"""
        try:
            # 4.构造输入文本：item_name + content
            texts = [
                (doc.get("item_name", "") or "") + "\n" + (doc.get("content", "") or "")
                for doc in batch
            ]

            # 5.批量调用BGE-M3生成向量
            embeddings = bge_m3_ef.encode(
                texts,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )

            self.logger.info(f"批次输入文本示例: {texts[0][:100]}")
            self.logger.info(f"稠密向量维度: {len(embeddings['dense_vecs'][0])}, 前5个: {embeddings['dense_vecs'][0][:5]}")
            self.logger.info(f"稀疏向量非零元素数: {len(embeddings['lexical_weights'][0])}, 前5个: {dict(list(embeddings['lexical_weights'][0].items())[:5])}")

            if not embeddings:
                self.logger.warning(f"批次 {start_idx + 1}-{start_idx + len(batch)} 未能生成向量")
                return batch

            # 处理结果
            output = []
            for j, doc in enumerate(batch):
                # 6.提取稠密向量
                dense_vector = embeddings["dense_vecs"][j].tolist()

                # 7.a提取稀疏向量（lexical_weights 已经是 List[dict] 格式，无需解析）
                sparse_dict = embeddings["lexical_weights"][j] if embeddings.get("lexical_weights") else {}
                # 7.b对稀疏向量做L2归一化
                sparse_vector = normalize_sparse_vector(sparse_dict)

                # 8.将原始切片和生成的向量合并为输出字典
                item = {
                    "content": doc.get("content"),
                    "title": doc.get("title"),
                    "parent_title": doc.get("parent_title", ""),
                    "part": doc.get("part", 0),
                    "file_title": doc.get("file_title"),
                    "item_name": doc.get("item_name"),
                    "dense_vector": dense_vector,
                    "sparse_vector": sparse_vector
                }
                output.append(item)

            self.logger.info(
                f"成功处理批次 {start_idx + 1}-{min(start_idx + len(batch), total)}/{total}"
            )
            return output
        except Exception as e:
            self.logger.error(
                f"批次 {start_idx + 1}-{start_idx + len(batch)} 处理失败: {e}"
            )
            # 返回原始数据，不含向量
            return batch