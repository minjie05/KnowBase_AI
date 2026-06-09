class ImportProcessError(Exception):
    """导入流程异常基类"""

    def __init__(self, message: str, node: str = "", details: str = "", node_name: str = "", cause: Exception = None):
        self.message = message
        self.node = node or node_name
        self.details = details
        self.cause = cause
        super().__init__(self.message)

    def __str__(self) -> str:
        parts = [self.message]
        if self.node:
            parts.append(f"[Node: {self.node}]")
        if self.details:
            parts.append(f"[Details: {self.details}]")
        return " ".join(parts)


class FileNotFoundError(ImportProcessError):
    """文件不存在"""
    pass


class UnsupportedFormatError(ImportProcessError):
    """不支持的文件格式"""
    pass


class FileTooLargeError(ImportProcessError):
    """文件过大"""
    pass


class ProcessingError(ImportProcessError):
    """处理失败"""
    pass


class ValidationError(ImportProcessError):
    """验证失败"""
    pass


class ImageProcessingError(ImportProcessError):
    """图片处理异常"""
    pass


class PdfProcessingError(ImportProcessError):
    """PDF处理异常"""
    pass


class EmbeddingError(ImportProcessError):
    """向量化异常"""
    pass


class MilvusError(ImportProcessError):
    """Milvus 操作异常"""
    pass
