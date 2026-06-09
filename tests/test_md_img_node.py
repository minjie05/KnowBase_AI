"""
MdImgNode 单元测试

测试 Markdown 图片处理节点的核心功能
"""

import sys
import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock

# Mock minio 模块，避免运行时依赖
sys.modules['minio'] = MagicMock()

sys.path.insert(0, str(Path(__file__).parent.parent / "shopkeeper_brain"))

import pytest
from unittest.mock import Mock, patch
from knowledge.processor.import_process.nodes.md_img import MdImgNode
from knowledge.processor.import_process.nodes.base import setup_logging


@pytest.fixture(autouse=True)
def setup():
    """自动配置日志"""
    setup_logging()


@pytest.fixture
def md_img_node():
    """创建 MdImgNode 实例"""
    return MdImgNode()


@pytest.fixture
def temp_test_dir():
    """创建临时测试目录"""
    temp_dir = tempfile.mkdtemp(prefix="md_img_test_")
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def sample_md_content():
    """示例 Markdown 内容"""
    return """# 测试文档

这是一段介绍文字。

![截图](images/screenshot.png)

## 安装步骤

按照以下步骤进行安装：

![流程图](images/flowchart.png)

### 注意事项

请确保网络连接正常。
"""


@pytest.fixture
def mock_config():
    """Mock 配置对象"""
    config = Mock()
    config.image_extensions = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
    config.minio_bucket = "test-bucket"
    config.get_minio_base_url = Mock(return_value="http://localhost:9000/test-bucket")
    config.vl_model = "gpt-4o"
    config.openai_api_key = "test-key"
    config.openai_api_base = "https://api.openai.com/v1"
    config.requests_per_minute = 60
    return config


class TestMdImgNode:
    """MdImgNode 测试类"""

    def test_node_name(self, md_img_node):
        """测试节点名称"""
        assert md_img_node.name == "md_img"

    def test_get_md_content_and_path_success(self, md_img_node, temp_test_dir, sample_md_content):
        """测试成功读取 Markdown 内容"""
        # 创建测试文件
        md_file = Path(temp_test_dir) / "test_doc.md"
        md_file.write_text(sample_md_content, encoding="utf-8")

        # 创建 images 目录
        images_dir = Path(temp_test_dir) / "images"
        images_dir.mkdir()
        (images_dir / "screenshot.png").touch()

        state = {"md_path": str(md_file)}
        content, md_path, images_path = md_img_node._get_md_content_and_path(state)

        assert content == sample_md_content
        assert md_path == md_file
        assert images_path == images_dir

    def test_get_md_content_and_path_empty(self, md_img_node):
        """测试空路径抛出异常"""
        state = {"md_path": ""}
        with pytest.raises(Exception):
            md_img_node._get_md_content_and_path(state)

    def test_find_image_contexts_in_md(self, md_img_node):
        """测试查找图片上下文"""
        md_content = """# 标题一

上文内容

![图片](test.png)

下文内容

## 标题二

其他内容"""

        contexts = md_img_node._find_image_contexts_in_md(md_content, "test.png")

        assert len(contexts) == 1
        section_heading, pre_text, post_text = contexts[0]
        assert section_heading == "# 标题一"
        assert "上文内容" in pre_text
        assert "下文内容" in post_text

    def test_find_image_contexts_no_heading(self, md_img_node):
        """测试没有标题时的上下文"""
        md_content = """没有标题

正文内容

![图片](test.png)

后续内容"""

        contexts = md_img_node._find_image_contexts_in_md(md_content, "test.png")

        assert len(contexts) == 1
        section_heading, pre_text, post_text = contexts[0]
        assert section_heading == ""
        assert "正文内容" in pre_text

    def test_extract_paragraphs_with_limit_forward(self, md_img_node):
        """测试正向提取段落"""
        lines = ["段落一", "续段落一", "", "段落二", "续段落二"]
        result = md_img_node._extract_paragraphs_with_limit(lines, 50, direction="forward")

        assert "段落一" in result

    def test_extract_paragraphs_with_limit_backward(self, md_img_node):
        """测试反向提取段落"""
        lines = ["段落一", "续段落一", "", "段落二", "续段落二"]
        result = md_img_node._extract_paragraphs_with_limit(lines, 50, direction="backward")

        assert "段落二" in result

    def test_extract_paragraphs_with_limit_skip_images(self, md_img_node):
        """测试提取时跳过图片行"""
        lines = ["正常文本", "", "![img](test.png)", "", "继续文本"]
        result = md_img_node._extract_paragraphs_with_limit(lines, 100, direction="forward")

        assert "![img]" not in result

    def test_scan_and_filter_images(self, md_img_node, temp_test_dir, sample_md_content, mock_config):
        """测试扫描和筛选图片"""
        images_dir = Path(temp_test_dir) / "images"
        images_dir.mkdir()

        # 创建图片文件
        (images_dir / "screenshot.png").touch()
        (images_dir / "flowchart.png").touch()
        (images_dir / "unused.png").touch()  # 未被引用的图片

        images_info = md_img_node._scan_and_filter_images(
            sample_md_content, images_dir, mock_config.image_extensions
        )

        # 只应该筛选出被引用的两张图片
        image_names = [img[0] for img in images_info]
        assert "screenshot.png" in image_names
        assert "flowchart.png" in image_names
        assert "unused.png" not in image_names

    def test_scan_and_filter_images_no_images_dir(self, md_img_node, temp_test_dir, mock_config):
        """测试 images 目录不存在"""
        md_dir = Path(temp_test_dir)
        md_content = "# Test"

        images_info = md_img_node._scan_and_filter_images(
            md_content, md_dir, mock_config.image_extensions
        )

        assert images_info == []

    def test_backup_new_md_file(self, md_img_node, temp_test_dir):
        """测试备份新文件"""
        original_file = Path(temp_test_dir) / "test.md"
        original_file.write_text("# Original", encoding="utf-8")

        new_content = "# Modified"
        new_path = md_img_node._backup_new_md_file(str(original_file), new_content)

        assert Path(new_path).exists()
        assert Path(new_path).read_text(encoding="utf-8") == new_content
        assert "_new.md" in new_path

    @patch("knowledge.processor.import_process.nodes.md_img.get_minio_client")
    @patch("knowledge.processor.import_process.nodes.md_img.get_config")
    def test_upload_images_and_replace_links(
        self, mock_get_config, mock_get_minio, md_img_node, temp_test_dir, mock_config
    ):
        """测试上传图片并替换链接"""
        mock_get_config.return_value = mock_config
        mock_minio = MagicMock()
        mock_get_minio.return_value = mock_minio

        # 创建测试图片
        img_path = Path(temp_test_dir) / "test.png"
        img_path.write_bytes(b"fake image data")

        target_images_info = [
            ("test.png", str(img_path), ("heading", "pre", "post"))
        ]
        image_summaries = {"test.png": "测试图片描述"}
        md_content = "Here is ![alt](test.png) image."

        result = md_img_node._upload_images_and_replace_links(
            mock_minio, "doc", target_images_info, image_summaries, md_content, mock_config
        )

        # 验证 MinIO 上传被调用
        mock_minio.fput_object.assert_called_once()
        # 验证链接被替换
        assert "http://localhost:9000/test-bucket/doc/test.png" in result
        assert "测试图片描述" in result

    @patch("knowledge.processor.import_process.nodes.md_img.get_minio_client")
    @patch("knowledge.processor.import_process.nodes.md_img.get_config")
    def test_upload_images_no_minio_client(
        self, mock_get_config, mock_get_minio, md_img_node, temp_test_dir, mock_config
    ):
        """测试 MinIO 客户端未初始化时使用 mock URL"""
        mock_get_config.return_value = mock_config
        mock_get_minio.return_value = None  # MinIO 未初始化

        img_path = Path(temp_test_dir) / "test.png"
        img_path.write_bytes(b"fake image data")

        target_images_info = [("test.png", str(img_path), ("", "", ""))]
        image_summaries = {"test.png": "描述"}
        md_content = "![alt](test.png)"

        result = md_img_node._upload_images_and_replace_links(
            None, "doc", target_images_info, image_summaries, md_content, mock_config
        )

        assert "http://mock-minio/" in result

    @patch("knowledge.processor.import_process.nodes.md_img.get_config")
    def test_process_skip_when_no_images_dir(self, mock_get_config, md_img_node, temp_test_dir):
        """测试没有 images 目录时跳过处理"""
        mock_get_config.return_value = Mock(image_extensions={".png"})

        md_file = Path(temp_test_dir) / "test.md"
        md_file.write_text("# Test", encoding="utf-8")

        state = {"md_path": str(md_file)}
        result = md_img_node.process(state)

        assert result["md_path"] == str(md_file)

    @patch("knowledge.processor.import_process.nodes.md_img.get_config")
    def test_process_skip_when_no_images_referenced(
        self, mock_get_config, md_img_node, temp_test_dir
    ):
        """测试没有引用图片时跳过处理"""
        mock_get_config.return_value = Mock(image_extensions={".png"})

        md_file = Path(temp_test_dir) / "test.md"
        md_file.write_text("# Test\n\nNo images here.", encoding="utf-8")

        images_dir = Path(temp_test_dir) / "images"
        images_dir.mkdir()
        (images_dir / "orphan.png").touch()  # 未被引用的图片

        state = {"md_path": str(md_file)}
        result = md_img_node.process(state)

        assert result["md_path"] == str(md_file)


class TestEnforceRateLimit:
    """速率限制测试"""

    def test_rate_limit_allows_under_limit(self, md_img_node):
        """测试未超过限制时直接通过"""
        from collections import deque
        timestamps = deque()

        # 不应阻塞
        md_img_node._enforce_rate_limit(timestamps, max_requests=10)

        assert len(timestamps) == 1

    def test_rate_limit_waits_when_over_limit(self, md_img_node):
        """测试超过限制时等待"""
        from collections import deque
        import time

        timestamps = deque()
        current_time = time.time()

        # 填满限制
        for i in range(5):
            timestamps.append(current_time - 50 + i)  # 都在窗口内

        start = time.time()
        md_img_node._enforce_rate_limit(timestamps, max_requests=5, window_seconds=60)
        elapsed = time.time() - start

        # 应该等待一段时间
        assert elapsed > 0


class TestCallVlmForSummary:
    """VLM 调用测试（需要 mock）"""

    @patch("builtins.open", create=True)
    @patch("knowledge.processor.import_process.nodes.md_img.base64.b64encode")
    def test_call_vlm_returns_summary(self, mock_b64, mock_open, md_img_node):
        """测试 VLM 返回摘要"""
        mock_b64.return_value = b"fake_base64_data"

        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "测试图片摘要"
        mock_client.chat.completions.create.return_value = mock_response

        # 创建临时图片文件
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name

        try:
            result = md_img_node._call_vlm_for_summary(
                client=mock_client,
                model_name="gpt-4o",
                image_path=temp_path,
                doc_title="测试文档",
                context_tuple=("## 标题", "上文", "下文")
            )

            assert result == "测试图片摘要"
        finally:
            os.unlink(temp_path)

    @patch("builtins.open", create=True)
    def test_call_vlm_read_error(self, mock_open, md_img_node):
        """测试图片读取失败"""
        mock_open.side_effect = IOError("File not found")

        result = md_img_node._call_vlm_for_summary(
            client=MagicMock(),
            model_name="gpt-4o",
            image_path="/nonexistent/image.png",
            doc_title="Test",
            context_tuple=("", "", "")
        )

        assert result == "图片读取失败"
