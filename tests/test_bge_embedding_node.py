"""
BgeEmbeddingNode 测试

测试 BGE-M3 向量化节点的处理逻辑
"""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "shopkeeper_brain"))

import pytest
from knowledge.processor.import_process.nodes.bge_embedding import BgeEmbeddingNode
from knowledge.processor.import_process.nodes.base import setup_logging


@pytest.fixture(autouse=True)
def setup():
    """自动配置日志"""
    setup_logging()


@pytest.fixture
def bge_embedding_node():
    """创建 BgeEmbeddingNode 实例"""
    return BgeEmbeddingNode()


class TestBgeEmbeddingNode:
    """BgeEmbeddingNode 测试类"""

    def test_normal_embedding(self, bge_embedding_node):
        """测试用例 1: 正常向量化"""
        mock_embeddings = {
            "dense": [np.array([0.1, 0.2, 0.3] * 341) for _ in range(2)],
            "sparse": MagicMock(
                indptr=np.array([0, 5, 10]),
                indices=np.array([1, 2, 3, 4, 5] * 2),
                data=np.array([0.5, 0.6, 0.7, 0.8, 0.9] * 2)
            )
        }

        state = {
            "chunks": [
                {"content": "测试内容1", "title": "标题1", "item_name": "商品1"},
                {"content": "测试内容2", "title": "标题2", "item_name": "商品2"}
            ]
        }

        with patch("knowledge.processor.import_process.nodes.bge_embedding.get_bge_m3_model") as mock_model:
            mock_model.return_value.encode_documents.return_value = mock_embeddings
            result = bge_embedding_node.process(state)

        assert "chunks" in result
        assert len(result["chunks"]) == 2
        assert "dense_vector" in result["chunks"][0]
        assert "sparse_vector" in result["chunks"][0]

    def test_chunks_empty(self, bge_embedding_node):
        """测试用例 2: chunks 为空"""
        state = {"chunks": []}

        with pytest.raises(Exception):
            bge_embedding_node.process(state)

    def test_chunks_none(self, bge_embedding_node):
        """测试用例 3: chunks 为 None"""
        state = {"chunks": None}

        with pytest.raises(Exception):
            bge_embedding_node.process(state)

    def test_chunks_not_list(self, bge_embedding_node):
        """测试用例 4: chunks 不是列表"""
        state = {"chunks": "not a list"}

        with pytest.raises(Exception):
            bge_embedding_node.process(state)

    def test_missing_item_name(self, bge_embedding_node):
        """测试用例 5: 缺少 item_name 字段"""
        mock_embeddings = {
            "dense": [np.array([0.1, 0.2, 0.3] * 341)],
            "sparse": MagicMock(
                indptr=np.array([0, 5]),
                indices=np.array([1, 2, 3, 4, 5]),
                data=np.array([0.5, 0.6, 0.7, 0.8, 0.9])
            )
        }

        state = {
            "chunks": [
                {"content": "测试内容"}
            ]
        }

        with patch("knowledge.processor.import_process.nodes.bge_embedding.get_bge_m3_model") as mock_model:
            mock_model.return_value.encode_documents.return_value = mock_embeddings
            result = bge_embedding_node.process(state)

        assert "chunks" in result
        assert len(result["chunks"]) == 1

    def test_batch_processing(self, bge_embedding_node):
        """测试用例 6: 批量处理多个切片"""
        mock_embeddings = {
            "dense": [np.array([0.1] * 1024) for _ in range(5)],
            "sparse": MagicMock(
                indptr=np.array([0, 3, 6, 9, 12, 15]),
                indices=np.array([1, 2, 3] * 5),
                data=np.array([0.5, 0.6, 0.7] * 5)
            )
        }

        state = {
            "chunks": [
                {"content": f"内容{i}", "title": f"标题{i}", "item_name": f"商品{i}"}
                for i in range(5)
            ]
        }

        with patch("knowledge.processor.import_process.nodes.bge_embedding.get_bge_m3_model") as mock_model:
            mock_model.return_value.encode_documents.return_value = mock_embeddings
            result = bge_embedding_node.process(state)

        assert len(result["chunks"]) == 5

    def test_bge_model_init_failure(self, bge_embedding_node):
        """测试用例 7: BGE-M3 初始化失败"""
        state = {"chunks": [{"content": "测试"}]}

        with patch("knowledge.processor.import_process.nodes.bge_embedding.get_bge_m3_model") as mock_model:
            mock_model.side_effect = Exception("模型加载失败")
            with pytest.raises(Exception):
                bge_embedding_node.process(state)

    def test_empty_embeddings_return(self, bge_embedding_node):
        """测试用例 8: 返回空 embeddings 时"""
        state = {
            "chunks": [
                {"content": "内容1"},
                {"content": "内容2"}
            ]
        }

        with patch("knowledge.processor.import_process.nodes.bge_embedding.get_bge_m3_model") as mock_model:
            mock_model.return_value.encode_documents.return_value = {}
            result = bge_embedding_node.process(state)

        # 应该返回原始 chunks
        assert "chunks" in result
        assert len(result["chunks"]) == 2

    def test_state_preserved(self, bge_embedding_node):
        """测试用例 9: 原有 state 数据被保留"""
        mock_embeddings = {
            "dense": [np.array([0.1] * 1024)],
            "sparse": MagicMock(
                indptr=np.array([0, 3]),
                indices=np.array([1, 2, 3]),
                data=np.array([0.5, 0.6, 0.7])
            )
        }

        state = {
            "chunks": [{"content": "内容"}],
            "task_id": "task_001",
            "existing_key": "existing_value"
        }

        with patch("knowledge.processor.import_process.nodes.bge_embedding.get_bge_m3_model") as mock_model:
            mock_model.return_value.encode_documents.return_value = mock_embeddings
            result = bge_embedding_node.process(state)

        assert result["task_id"] == "task_001"
        assert result["existing_key"] == "existing_value"

    def test_node_name(self, bge_embedding_node):
        """测试用例 10: 节点名称正确"""
        assert bge_embedding_node.name == "bge_embedding"

    def test_callable_interface(self, bge_embedding_node):
        """测试用例 11: 节点可作为可调用对象使用（LangGraph 兼容）"""
        mock_embeddings = {
            "dense": [np.array([0.1] * 1024)],
            "sparse": MagicMock(
                indptr=np.array([0, 3]),
                indices=np.array([1, 2, 3]),
                data=np.array([0.5, 0.6, 0.7])
            )
        }

        state = {
            "chunks": [{"content": "内容"}],
            "task_id": "task_langgraph"
        }

        with patch("knowledge.processor.import_process.nodes.bge_embedding.get_bge_m3_model") as mock_model, \
             patch("knowledge.processor.import_process.nodes.base.add_running_task"), \
             patch("knowledge.processor.import_process.nodes.base.add_done_task"):
            mock_model.return_value.encode_documents.return_value = mock_embeddings
            result = bge_embedding_node(state)

        assert "chunks" in result
        assert result["task_id"] == "task_langgraph"
