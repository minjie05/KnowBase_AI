"""
PdfToMdNode 测试

测试 PDF 转 Markdown 节点的处理逻辑
"""

import sys
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent / "shopkeeper_brain"))

import pytest
from knowledge.processor.import_process.nodes.pdf_to_md import PdfToMdNode
from knowledge.processor.import_process.nodes.base import setup_logging


@pytest.fixture(autouse=True)
def setup():
    """自动配置日志"""
    setup_logging()


@pytest.fixture
def pdf_to_md_node():
    """创建 PdfToMdNode 实例"""
    return PdfToMdNode()


class TestPdfToMdNode:
    """PdfToMdNode 测试类"""

    def test_normal_conversion(self, pdf_to_md_node, tmp_path):
        """测试用例 1: 正常 PDF 转换"""
        # 创建临时 PDF 文件
        test_pdf = tmp_path / "test.pdf"
        test_pdf.write_bytes(b"%PDF-1.4 fake content")
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        state = {
            "pdf_path": str(test_pdf),
            "file_dir": str(output_dir)
        }

        # 模拟 MinerU 命令执行成功
        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.stdout = iter([])
            mock_proc.wait.return_value = 0
            mock_popen.return_value = mock_proc

            result = pdf_to_md_node.process(state)

        # 验证结果
        assert "md_path" in result
        md_path = Path(result["md_path"])
        assert md_path.name == "test.md"
        assert md_path.parent.name == "hybrid_auto"
        assert md_path.parent.parent.name == "test"

    def test_pdf_path_empty(self, pdf_to_md_node):
        """测试用例 2: PDF 路径为空"""
        state = {"pdf_path": ""}
        result = pdf_to_md_node.process(state)

        # 空路径时返回原始 state，不添加 md_path
        assert result == state
        assert "md_path" not in result

    def test_pdf_file_not_exists(self, pdf_to_md_node):
        """测试用例 3: PDF 文件不存在"""
        state = {"pdf_path": "D:/not_exist/file.pdf"}
        result = pdf_to_md_node.process(state)

        # 文件不存在时返回原始 state，不添加 md_path
        assert result == state
        assert "md_path" not in result

    def test_output_dir_empty_uses_pdf_parent(self, pdf_to_md_node, tmp_path):
        """测试用例 4: 输出目录为空时使用 PDF 所在目录"""
        test_pdf = tmp_path / "document.pdf"
        test_pdf.write_bytes(b"%PDF-1.4 fake content")

        state = {
            "pdf_path": str(test_pdf),
            "file_dir": ""
        }

        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.stdout = iter([])
            mock_proc.wait.return_value = 0
            mock_popen.return_value = mock_proc

            result = pdf_to_md_node.process(state)

        # 输出目录默认为 PDF 所在目录
        md_path = Path(result["md_path"])
        assert md_path.parent.parent.name == "document"  # stem 不含扩展名

    def test_mineru_conversion_failure(self, pdf_to_md_node, tmp_path):
        """测试用例 5: MinerU 转换失败"""
        test_pdf = tmp_path / "failed.pdf"
        test_pdf.write_bytes(b"%PDF-1.4 fake content")
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        state = {
            "pdf_path": str(test_pdf),
            "file_dir": str(output_dir)
        }

        # 模拟 MinerU 命令执行失败
        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.stdout = iter(["error line 1", "error line 2"])
            mock_proc.wait.return_value = 1  # 失败返回码
            mock_popen.return_value = mock_proc

            result = pdf_to_md_node.process(state)

        # 转换失败时返回原始 state，不添加 md_path
        assert result == state
        assert "md_path" not in result

    def test_state_preserved(self, pdf_to_md_node, tmp_path):
        """测试用例 6: 原有 state 数据被保留"""
        test_pdf = tmp_path / "preserve.pdf"
        test_pdf.write_bytes(b"%PDF-1.4 fake content")
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        state = {
            "pdf_path": str(test_pdf),
            "file_dir": str(output_dir),
            "task_id": "task_001",
            "existing_key": "existing_value"
        }

        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.stdout = iter([])
            mock_proc.wait.return_value = 0
            mock_popen.return_value = mock_proc

            result = pdf_to_md_node.process(state)

        # 原有数据被保留
        assert result["task_id"] == "task_001"
        assert result["existing_key"] == "existing_value"
        assert "md_path" in result

    def test_mineru_command_args(self, pdf_to_md_node, tmp_path):
        """测试用例 7: 验证 MinerU 命令参数正确"""
        test_pdf = tmp_path / "args_test.pdf"
        test_pdf.write_bytes(b"%PDF-1.4 fake content")
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        state = {
            "pdf_path": str(test_pdf),
            "file_dir": str(output_dir)
        }

        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.stdout = iter([])
            mock_proc.wait.return_value = 0
            mock_popen.return_value = mock_proc

            pdf_to_md_node.process(state)

            # 验证调用参数
            mock_popen.assert_called_once()
            call_args = mock_popen.call_args[0][0]

            assert "mineru" in call_args
            assert "-p" in call_args
            assert str(test_pdf) in call_args
            assert "-o" in call_args
            assert str(output_dir) in call_args
            assert "--source" in call_args
            assert "local" in call_args

    def test_file_with_chinese_name(self, pdf_to_md_node, tmp_path):
        """测试用例 8: 带中文字符的文件名"""
        test_pdf = tmp_path / "测试文档.pdf"
        test_pdf.write_bytes(b"%PDF-1.4 fake content")
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        state = {
            "pdf_path": str(test_pdf),
            "file_dir": str(output_dir)
        }

        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.stdout = iter([])
            mock_proc.wait.return_value = 0
            mock_popen.return_value = mock_proc

            result = pdf_to_md_node.process(state)

        md_path = Path(result["md_path"])
        assert md_path.name == "测试文档.md"
        assert md_path.parent.name == "hybrid_auto"

    def test_mineru_output_streaming(self, pdf_to_md_node, tmp_path):
        """测试用例 9: 验证 MinerU 输出被正确消费"""
        test_pdf = tmp_path / "stream.pdf"
        test_pdf.write_bytes(b"%PDF-1.4 fake content")
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        state = {
            "pdf_path": str(test_pdf),
            "file_dir": str(output_dir)
        }

        log_lines = ["Processing page 1...", "Processing page 2...", "Done!"]

        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.stdout = iter(log_lines)
            mock_proc.wait.return_value = 0
            mock_popen.return_value = mock_proc

            result = pdf_to_md_node.process(state)

        # 确认 stdout 被遍历消费（无报错即通过）
        assert mock_proc.stdout is not None
        assert "md_path" in result

    def test_node_name(self, pdf_to_md_node):
        """测试用例 10: 节点名称正确"""
        assert pdf_to_md_node.name == "pdf_to_md"

    def test_callable_interface(self, pdf_to_md_node, tmp_path):
        """测试用例 11: 节点可作为可调用对象使用（LangGraph 兼容）"""
        test_pdf = tmp_path / "callable.pdf"
        test_pdf.write_bytes(b"%PDF-1.4 fake content")
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        state = {
            "pdf_path": str(test_pdf),
            "file_dir": str(output_dir),
            "task_id": "task_langgraph"
        }

        with patch("subprocess.Popen") as mock_popen:
            mock_proc = MagicMock()
            mock_proc.stdout = iter([])
            mock_proc.wait.return_value = 0
            mock_popen.return_value = mock_proc

            # 模拟 BaseNode.__call__
            result = pdf_to_md_node(state)

        assert "md_path" in result
        assert result["task_id"] == "task_langgraph"
