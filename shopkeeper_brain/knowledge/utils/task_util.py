from typing import Optional, Dict, Any
from datetime import datetime

_running_tasks: Dict[str, Dict[str, Any]] = {}
_completed_tasks: Dict[str, Dict[str, Any]] = {}


def add_running_task(
    task_id: str,
    task_type: str,
    file_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """
    添加一个正在运行的任务

    Args:
        task_id: 任务唯一标识
        task_type: 任务类型 (如 "pdf_import", "chunking")
        file_path: 相关文件路径
        metadata: 额外元数据
    """
    _running_tasks[task_id] = {
        "task_id": task_id,
        "task_type": task_type,
        "file_path": file_path,
        "metadata": metadata or {},
        "started_at": datetime.now().isoformat(),
        "status": "running"
    }


def add_done_task(
    task_id: str,
    status: str = "completed",
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None
) -> None:
    """
    标记任务完成

    Args:
        task_id: 任务唯一标识
        status: 完成状态 ("completed" | "failed" | "cancelled")
        result: 任务结果
        error: 错误信息（如果失败）
    """
    if task_id in _running_tasks:
        task = _running_tasks.pop(task_id)
        task.update({
            "status": status,
            "completed_at": datetime.now().isoformat(),
            "result": result,
            "error": error
        })
        _completed_tasks[task_id] = task


def get_task_status(task_id: str) -> Optional[Dict[str, Any]]:
    """获取任务状态"""
    if task_id in _running_tasks:
        return _running_tasks[task_id]
    if task_id in _completed_tasks:
        return _completed_tasks[task_id]
    return None


def get_running_tasks() -> Dict[str, Dict[str, Any]]:
    """获取所有运行中的任务"""
    return _running_tasks.copy()


def clear_completed_tasks() -> None:
    """清空已完成任务记录"""
    _completed_tasks.clear()
