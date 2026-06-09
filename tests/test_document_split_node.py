"""
DocumentSplitNode 测试

测试文档切分节点的处理逻辑
"""

import sys
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent / "shopkeeper_brain"))

import pytest
from knowledge.processor.import_process.nodes.document_split import DocumentSplitNode
from knowledge.processor.import_process.nodes.base import setup_logging


@pytest.fixture(autouse=True)
def setup():
    """自动配置日志"""
    setup_logging()


@pytest.fixture
def document_split_node():
    """创建 DocumentSplitNode 实例"""
    return DocumentSplitNode()


@pytest.fixture
def mock_config():
    """模拟配置对象"""
    config = MagicMock()
    config.max_content_length = 500
    config.min_content_length = 50
    return config


class TestDocumentSplitNode:
    """DocumentSplitNode 测试类"""

    def test_basic_split_by_headings(self, document_split_node, mock_config):
        """测试用例 1: 基本按标题切分"""
        md_content = """# 第一章

这是第一章的内容。

## 第一节

这是第一节的内容。

# 第二章

这是第二章的内容。
"""
        state = {
            "md_content": md_content,
            "file_title": "测试文档",
            "file_dir": ""
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        assert "chunks" in result
        chunks = result["chunks"]
        assert len(chunks) >= 2

    def test_no_title_document(self, document_split_node, mock_config):
        """测试用例 2: 无标题文档作为单个 chunk 处理"""
        md_content = """这是一段没有标题的文档内容。
包含多行文字。

可以有很多段落。
"""
        state = {
            "md_content": md_content,
            "file_title": "无标题文档",
            "file_dir": ""
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        chunks = result["chunks"]
        assert len(chunks) == 1
        assert chunks[0]["title"] == "无标题"

    def test_empty_content(self, document_split_node, mock_config):
        """测试用例 3: 空内容抛出异常"""
        state = {
            "md_content": "",
            "file_title": "空文档",
            "file_dir": ""
        }

        with pytest.raises(Exception):
            with patch.object(document_split_node, "config", mock_config):
                document_split_node.process(state)

    def test_code_fence_preserved(self, document_split_node, mock_config):
        """测试用例 4: 代码围栏内的标题不被识别"""
        md_content = """# 正常标题

正文内容

```
# 这不是标题
code here
```

## 另一个标题

更多内容
"""
        state = {
            "md_content": md_content,
            "file_title": "代码测试",
            "file_dir": ""
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        chunks = result["chunks"]
        # 第一个 chunk 应包含代码围栏
        first_chunk_content = chunks[0]["content"]
        assert "```" in first_chunk_content

    def test_long_section_split(self, document_split_node, mock_config):
        """测试用例 5: 超长章节二次切分"""
        # 创建一个超长段落
        long_paragraph = "这是测试内容。" * 200  # 约 2400 字符
        md_content = f"""# 长章节

{long_paragraph}
"""
        state = {
            "md_content": md_content,
            "file_title": "长文档",
            "file_dir": ""
        }

        mock_config.max_content_length = 200
        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        chunks = result["chunks"]
        # 应该被切分成多个 chunk
        assert len(chunks) > 1
        # 每个 chunk 的 content 长度应不超过 max_content_length
        for chunk in chunks:
            assert len(chunk["content"]) <= mock_config.max_content_length + len("# 长章节\n\n")

    def test_chunk_structure(self, document_split_node, mock_config):
        """测试用例 6: chunk 结构正确"""
        md_content = """# 标题一

内容一。

# 标题二

内容二。
"""
        state = {
            "md_content": md_content,
            "file_title": "结构测试",
            "file_dir": ""
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        chunks = result["chunks"]
        for chunk in chunks:
            assert "title" in chunk
            assert "content" in chunk
            assert "file_title" in chunk
            assert chunk["content"].startswith(chunk["title"])

    def test_file_title_preserved(self, document_split_node, mock_config):
        """测试用例 7: file_title 被正确传递"""
        md_content = """# 章节

内容。
"""
        state = {
            "md_content": md_content,
            "file_title": "我的文档",
            "file_dir": ""
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        for chunk in result["chunks"]:
            assert chunk["file_title"] == "我的文档"

    def test_state_preserved(self, document_split_node, mock_config):
        """测试用例 8: 原有 state 数据被保留"""
        md_content = """# 标题

内容。
"""
        state = {
            "md_content": md_content,
            "file_title": "测试",
            "file_dir": "",
            "task_id": "task_001",
            "existing_key": "existing_value"
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        assert result["task_id"] == "task_001"
        assert result["existing_key"] == "existing_value"
        assert "chunks" in result

    def test_multiple_heading_levels(self, document_split_node, mock_config):
        """测试用例 9: 多级标题处理"""
        md_content = """# 一级标题

内容

## 二级标题

子内容

### 三级标题

更子内容

# 另一个一级

内容
"""
        state = {
            "md_content": md_content,
            "file_title": "多级标题",
            "file_dir": ""
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        chunks = result["chunks"]
        titles = [c["title"] for c in chunks]
        assert "# 一级标题" in titles
        assert "## 二级标题" in titles
        assert "### 三级标题" in titles

    def test_backup_to_json(self, document_split_node, mock_config, tmp_path):
        """测试用例 10: 备份到 JSON 文件"""
        md_content = """# 备份测试

内容。
"""
        state = {
            "md_content": md_content,
            "file_title": "备份测试",
            "file_dir": str(tmp_path)
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node.process(state)

        backup_file = tmp_path / "chunks.json"
        assert backup_file.exists()
        with open(backup_file, "r", encoding="utf-8") as f:
            backup_data = json.load(f)
        assert isinstance(backup_data, list)

    def test_split_by_headings_method(self, document_split_node):
        """测试用例 11: 直接测试 _split_by_headings 方法"""
        md_content = """# 标题1

内容1

## 标题2

内容2
"""
        sections, has_title = document_split_node._split_by_headings(md_content, "测试")

        assert has_title is True
        assert len(sections) == 2
        assert sections[0]["title"] == "# 标题1"
        assert "内容1" in sections[0]["body"]

    def test_split_long_section_method(self, document_split_node):
        """测试用例 12: 直接测试 _split_long_section 方法"""
        long_body = "测试内容。" * 100
        section = {
            "title": "# 长标题",
            "body": long_body,
            "file_title": "测试"
        }

        result = document_split_node._split_long_section(section, max_length=100)

        # 应该被切分
        assert len(result) > 1
        # 子片段应该有 parent_title 和 part
        assert all("parent_title" in r for r in result)
        assert all("part" in r for r in result)

    def test_pack_by_sentences_method(self, document_split_node):
        """测试用例 13: 直接测试 _pack_by_sentences 方法"""
        para = "这是第一句。这是第二句？这是第三句！这是第四句。"
        result = document_split_node._pack_by_sentences(para, max_len=15)

        # 按句子边界切分
        assert len(result) > 1
        for piece in result:
            assert len(piece) <= 15

    def test_assemble_content_method(self, document_split_node):
        """测试用例 14: 直接测试 _assemble_content 方法"""
        sections = [
            {"title": "# 标题", "body": "内容", "file_title": "文件"},
            {"title": "# 标题2", "body": "内容2", "file_title": "文件", "parent_title": "# 标题", "part": 1}
        ]

        result = document_split_node._assemble_content(sections)

        assert len(result) == 2
        assert result[0]["content"] == "# 标题\n\n内容"
        assert result[1]["parent_title"] == "# 标题"
        assert result[1]["part"] == 1
        assert "body" not in result[0]  # body 字段被清理

    def test_node_name(self, document_split_node):
        """测试用例 15: 节点名称正确"""
        assert document_split_node.name == "document_split"

    def test_callable_interface(self, document_split_node, mock_config):
        """测试用例 16: 节点可作为可调用对象使用（LangGraph 兼容）"""
        md_content = """# 标题

内容。
"""
        state = {
            "md_content": md_content,
            "file_title": "测试",
            "file_dir": "",
            "task_id": "task_langgraph"
        }

        with patch.object(document_split_node, "config", mock_config):
            result = document_split_node(state)

        assert "chunks" in result
        assert result["task_id"] == "task_langgraph"
