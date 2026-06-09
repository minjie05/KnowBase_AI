"""
Entry 节点测试

测试不同文件类型的处理逻辑（pytest 风格）
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "shopkeeper_brain"))

import pytest
from knowledge.processor.import_process.nodes.entry import EntryNode
from knowledge.processor.import_process.nodes.base import setup_logging


@pytest.fixture(autouse=True)
def setup():
    """自动配置日志"""
    setup_logging()


@pytest.fixture
def entry_node():
    """创建 EntryNode 实例"""
    return EntryNode()


class TestEntryNode:
    """EntryNode 测试类"""

    def test_pdf_file(self, entry_node):
        """测试用例 1: PDF 文件"""
        state = {
            "import_file_path": "D:/docs/万用表的使用.pdf"
        }
        result = entry_node.process(state)

        assert result["is_pdf_read_enabled"] is True
        assert result["pdf_path"] == "D:/docs/万用表的使用.pdf"
        assert result["file_title"] == "万用表的使用"

    def test_md_file(self, entry_node):
        """测试用例 2: MD 文件"""
        state = {
            "import_file_path": "D:/docs/使用指南.md"
        }
        result = entry_node.process(state)

        assert result["is_md_read_enabled"] is True
        assert result["md_path"] == "D:/docs/使用指南.md"
        assert result["file_title"] == "使用指南"

    def test_empty_path(self, entry_node):
        """测试用例 3: 空路径"""
        state = {"import_file_path": ""}
        result = entry_node.process(state)

        assert result == state  # 直接返回原始 state
        assert "is_pdf_read_enabled" not in result
        assert "is_md_read_enabled" not in result

    def test_unsupported_format(self, entry_node):
        """测试用例 4: 不支持的文件类型"""
        state = {
            "import_file_path": "D:/docs/document.docx"
        }
        result = entry_node.process(state)

        assert result["file_title"] == "document"
        assert result.get("is_pdf_read_enabled", False) is False
        assert result.get("is_md_read_enabled", False) is False

    def test_state_preserved(self, entry_node):
        """测试原有 state 数据被保留"""
        state = {
            "import_file_path": "D:/docs/test.pdf",
            "task_id": "task_001",
            "existing_key": "existing_value"
        }
        result = entry_node.process(state)

        assert result["task_id"] == "task_001"
        assert result["existing_key"] == "existing_value"
        assert result["is_pdf_read_enabled"] is True

    def test_file_with_multiple_dots(self, entry_node):
        """测试带多个点的文件名"""
        state = {
            "import_file_path": "D:/docs/report.2024.final.pdf"
        }
        result = entry_node.process(state)

        assert result["file_title"] == "report.2024.final"
        assert result["is_pdf_read_enabled"] is True
