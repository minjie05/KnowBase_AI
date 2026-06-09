import json
import sys
from pathlib import Path

# 将 shopkeeper_brain 加入 sys.path，使 knowledge.xxx 导入生效
shopkeeper_brain_root = Path(__file__).resolve().parents[4]
if str(shopkeeper_brain_root) not in sys.path:
    sys.path.insert(0, str(shopkeeper_brain_root))

try:
    from .base import BaseNode
except ImportError:
    from knowledge.processor.import_process.nodes.base import BaseNode


class EntryNode(BaseNode):
    """
    入口节点

    根据输入文件的扩展名设置相应的处理标志，
    决定后续流程走 PDF 转换分支还是直接处理 MD 分支。
    """

    name = "entry"

    def process(self, state: dict) -> dict:
        """
        处理入口节点

        1. 获取输入文件路径
        2. 检测文件类型
        3. 设置相应的处理标志
        4. 提取文件标题

        Args:
            state: 图状态

        Returns:
            更新后的状态
        """

        # Step 1: 获取并验证路径
        self.log_step("step_1", "获取文件路径")
        file_path = state.get("import_file_path", "")

        if not file_path:
            self.logger.warning(f"[{self.name}] import_file_path 为空，跳过文件类型检测")
            return state

        # Step 2: 解析文件类型
        path = Path(file_path)
        suffix = path.suffix.lower()

        self.log_step("step_2", f"检测到文件类型: {suffix}")

        # Step 3: 设置处理标志
        if suffix == ".pdf":
            self.logger.info("启用 PDF 读取流程")
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = file_path
        elif suffix == ".md":
            self.logger.info("启用 MD 读取流程")
            state["is_md_read_enabled"] = True
            state["md_path"] = file_path
        else:
            self.logger.warning(f"不支持的文件类型: {suffix}")

        # Step 4: 提取文件标题（不含扩展名）
        state["file_title"] = path.stem
        self.log_step("step_3", f"文件标题: {state['file_title']}")

        return state


if __name__ == '__main__':
    # pdf_path = r"D:\develop\develop\workspace\pycharm\251020\shopkeeper_brain\knowledge\processor\import_process\import_temp_dir\万用表的使用.pdf"
    # 方式一： 直接实例该节点对象 调用process方法
    # setup_logging()
    # # 1. 构建该节点需要的state
    test_entry_state = {
        "file_dir":r"/Users/Minjie_1/Documents/AI/code/my_rag_202605/shopkeeper_brain/docs/output",
        "import_file_path": r"/Users/Minjie_1/Documents/AI/code/my_rag_202605/shopkeeper_brain/docs/万用表RS-12的使用.pdf"
    }
    #
    # # 2. 实例EntryNode节点
    entry_node = EntryNode()
    #
    # # 3. 调用process方法
    processed_state = entry_node.process(test_entry_state)
    #
    # # 序列化打印
    print(json.dumps(processed_state, ensure_ascii=False, indent=4))