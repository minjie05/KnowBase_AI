"""
PDF 转 Markdown 节点

使用 MinerU 将 PDF 文档转换为 Markdown 格式
"""

from pathlib import Path
from typing import Dict, Any
import subprocess
import time
import os

from .base import BaseNode


class PdfToMdNode(BaseNode):
    """
    PDF 转 Markdown 节点

    调用 MinerU 命令行工具将 PDF 转换为 Markdown，
    支持实时输出转换日志。
    """

    name = "pdf_to_md"

    def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行 PDF 转换

        1. 验证 PDF 路径
        2. 执行 MinerU 转换
        3. 处理转换结果

        Args:
            state: 图状态

        Returns:
            更新后的状态（包含 md_path）
        """
        self.log_step("step_1", "验证路径")

        # 验证路径
        pdf_path_obj, output_dir_obj = self._validate_paths(state)
        if not pdf_path_obj:
            return state

        # 检查同名 MD 是否已存在（跳过重复转换）
        expected_md_path = self._get_output_path(pdf_path_obj, output_dir_obj)
        self.logger.warning(f"expected_md_path = {expected_md_path}, exists = {Path(expected_md_path).exists()}")
        
        if Path(expected_md_path).exists():
            self.logger.info(f"同名 MD 已存在，跳过 PDF 转换: {expected_md_path}")
            state["md_path"] = expected_md_path
            return state

        # 执行转换
        return_code = self._execute_mineru(pdf_path_obj, output_dir_obj)

        # 处理结果
        if return_code == 0:
            md_path = self._get_output_path(pdf_path_obj, output_dir_obj)
            state["md_path"] = md_path
            self.logger.info(f"MD 文件路径: {md_path}")
        else:
            self.logger.warning("MinerU 转换失败，跳过后续处理")

        return state

    def _validate_paths(self, state: Dict[str, Any]) -> tuple:
        """
        验证 PDF 路径和输出目录

        Args:
            state: 图状态

        Returns:
            (pdf_path_obj, output_dir_obj) 元组
        """
        # 获取 PDF 路径
        pdf_path = state.get("pdf_path", "")
        if not pdf_path:
            self.logger.warning(f"[{self.name}] pdf_path 为空，跳过 PDF 转换")
            return None, None

        pdf_path_obj = Path(pdf_path)
        self.logger.warning(f"[{self.name}] pdf_path_obj.exists() = {pdf_path_obj.exists()}")
        if not pdf_path_obj.exists():
            self.logger.warning(f"[{self.name}] PDF 文件不存在: {pdf_path}")
            return None, None

        # 获取输出目录
        output_dir = state.get("file_dir", "")
        if not output_dir:
            # 默认输出到 PDF 所在目录
            output_dir = str(pdf_path_obj.parent)

        output_dir_obj = Path(output_dir)
        self.logger.info(f"处理 PDF: {pdf_path_obj.name}")

        return pdf_path_obj, output_dir_obj
    
    def _execute_mineru(self, pdf_path_obj: Path, output_dir_obj: Path) -> int:
        """
        执行 MinerU 命令

        Args:
            pdf_path_obj: PDF 文件 Path 对象
            output_dir_obj: 输出目录 Path 对象

        Returns:
            命令返回码（0 表示成功）
        """
        self.log_step("step_2", "执行 MinerU 转换")

        # 1. 构建命令
        cmd = [
            "mineru",
            "-p", str(pdf_path_obj),
            "-o", str(output_dir_obj),
        ]

        self.logger.info(f"执行命令: {' '.join(cmd)}")
        start_ts = time.time()

        # 2. 设置环境变量（使用 HF 镜像下载 + CPU 模式）
        mineru_env = os.environ.copy()
        mineru_env["HF_ENDPOINT"] = "https://hf-mirror.com"
        mineru_env["MINERU_DEVICE_MODE"] = "cpu"

        # 3. 调用命令行工具
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,     # 捕获标准输出
            stderr=subprocess.STDOUT,   # 合并错误到 stdout
            text=True,                  # 文本模式
            encoding="utf-8",
            errors="replace",           # 遇到乱码时替换
            env=mineru_env,             # 传递环境变量
            bufsize=1,                  # 行缓冲（实时输出）
        )

        # 4. 实时输出日志
        for line in proc.stdout:
            self.logger.debug(f"[mineru] {line.rstrip()}")

        # 5. 等待命令完成
        return_code = proc.wait()

        elapsed = time.time() - start_ts
        if return_code == 0:
            self.logger.info(f"转换完成，耗时: {elapsed:.2f} 秒")
        else:
            self.logger.error("转换失败")

        return return_code

    def _get_output_path(self, pdf_path_obj: Path, output_dir_obj: Path) -> str:
        """
        获取转换结果路径

        MinerU 输出目录结构:
        output_dir/
          └── 文件名/
               └── auto/
                    ├── 文件名.md
                    └── images/

        Args:
            pdf_path_obj: PDF 文件 Path 对象
            output_dir_obj: 输出目录 Path 对象

        Returns:
            Markdown 文件路径字符串
        """
        file_stem = pdf_path_obj.stem
        md_path = output_dir_obj / file_stem / "auto" / f"{file_stem}.md"
        return str(md_path)