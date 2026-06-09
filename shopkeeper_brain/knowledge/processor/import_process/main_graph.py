import json
import os
import sys
from pathlib import Path

# 切换工作目录到 .env 文件所在目录，确保 pymilvus 等库的 load_dotenv() 不会误读其他文件
_env_dir = Path(__file__).resolve().parents[2]
os.chdir(_env_dir)

from dotenv import load_dotenv

# 猴子补丁 dotenv.load_dotenv：对所有无参数的 load_dotenv() 调用强制使用正确的 .env 路径
_orig_load_dotenv = load_dotenv

def _safe_load_dotenv(*args, **kwargs):
    kwargs.setdefault("override", True)
    if not args and not kwargs.get("dotenv_path"):
        kwargs["dotenv_path"] = _env_dir / ".env"
    return _orig_load_dotenv(*args, **kwargs)

import dotenv
dotenv.load_dotenv = _safe_load_dotenv
dotenv.find_dotenv = lambda *a, **kw: str(_env_dir / ".env")

# 加载 .env 环境变量（override=True 确保每次重新加载）
dotenv_path = _env_dir / ".env"
load_dotenv(dotenv_path, override=True)
print(f"[DEBUG] Loaded .env from: {dotenv_path}, OPENAI_API_KEY={'set' if os.getenv('OPENAI_API_KEY') else 'NOT SET'}")

# 将 shopkeeper_brain 加入 sys.path，使 knowledge.xxx 导入生效
shopkeeper_brain_root = Path(__file__).resolve().parents[3]
if str(shopkeeper_brain_root) not in sys.path:
    sys.path.insert(0, str(shopkeeper_brain_root))

from typing import TypedDict, List, Any, Dict
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from knowledge.processor.import_process.nodes.node1_entry import EntryNode
from knowledge.processor.import_process.nodes.node2_pdf_to_md import PdfToMdNode
from knowledge.processor.import_process.nodes.node3_md_img import MdImgNode
from knowledge.processor.import_process.nodes.node4_document_split import DocumentSplitNode
from knowledge.processor.import_process.nodes.node5_item_name_recognition import ItemNameRecognitionNode
from knowledge.processor.import_process.nodes.node6_bge_embedding import BgeEmbeddingNode
from knowledge.processor.import_process.nodes.node7_import_milvus import ImportMilvusNode
from knowledge.processor.import_process.nodes.node8_knowledge_graph import KnowledgeGraphNode
from knowledge.processor.import_process.nodes.base import setup_logging


class ImportGraphState(TypedDict, total=False):
    import_file_path: str
    file_dir: str
    is_pdf_read_enabled: bool
    is_md_read_enabled: bool
    pdf_path: str
    md_path: str
    md_content: str
    file_title: str
    item_name: str
    chunks: List[Dict[str, Any]]
    task_id: str


def import_router(state: ImportGraphState):
    if state.get('is_md_read_enabled'):
        return "md_img_node"
    if state.get('is_pdf_read_enabled'):
        return "pdf_to_md_node"
    return END  # 安全降级

def create_import_graph() -> CompiledStateGraph:
    """
    定义导入业务的graph状态拓扑谱（langgraph构建流水线）整个流水线各个节点要读取或者写入的节点。
    Returns:

    """
    # 1. 定义状态图
    graph_pineline = StateGraph(ImportGraphState)  # type:ignore

    # 2. 定义节点（入口、结束节点、自己需要添加的）
    # 2.1 定义入口节点
    graph_pineline.set_entry_point("entry_node")

    # 2.2 添加剩下的节点
    nodes = {
        "entry_node": EntryNode(),
        "pdf_to_md_node": PdfToMdNode(),
        "md_img_node": MdImgNode(),
        "document_split_node": DocumentSplitNode(),
        "item_name_recognition_node": ItemNameRecognitionNode(),
        "bge_embedding_node": BgeEmbeddingNode(),
        "import_milvus_node": ImportMilvusNode(),
        "knowledge_graph_node": KnowledgeGraphNode(),
    }

    for key, value in nodes.items():
        graph_pineline.add_node(key, value)

    # 3. 定义边（顺序边、条件边）
    # source:  路由开始节点
    # path:    路由函数
    # path_map 路由函数的映射

    graph_pineline.add_conditional_edges("entry_node",
                                         import_router,
                                         {
                                             "md_img_node": "md_img_node",
                                             "pdf_to_md_node": "pdf_to_md_node",
                                             END: END
                                         }
                                         )

    # PDF 转换后继续处理图片
    graph_pineline.add_edge("pdf_to_md_node", "md_img_node")

    # 图片处理完成后进入文档切分
    graph_pineline.add_edge("md_img_node", "document_split_node")

    # 文档切分完成后进入商品名称识别
    graph_pineline.add_edge("document_split_node", "item_name_recognition_node")

    # 商品名称识别完成后进入向量生成
    graph_pineline.add_edge("item_name_recognition_node", "bge_embedding_node")

    # 向量生成完成后进入 Milvus 导入
    graph_pineline.add_edge("bge_embedding_node", "import_milvus_node")

    # Milvus 导入完成后进入知识图谱构建
    graph_pineline.add_edge("import_milvus_node", "knowledge_graph_node")

    # 4. 编译（编排）
    return graph_pineline.compile()

kb_import__graph_app = create_import_graph()

# 测试使用
def run_import_graph(import_file_path: str, file_dir: str):
    # 1. 构建state
    state = {
        "import_file_path": import_file_path,
        "file_dir": file_dir
    }

    init_state = ImportGraphState(**state)

    def _truncate(val, max_len=300):
        if isinstance(val, str):
            return val[:max_len] + "..." if len(val) > max_len else val
        return val

    def _state_diff(before, after, node_name):
        """打印节点前后的 state 差异"""
        print(f"\n{'='*60}")
        print(f"[{node_name}] 运行前 state keys: {list(before.keys())}")
        print(f"[{node_name}] 运行后 state keys: {list(after.keys())}")
        all_keys = set(before.keys()) | set(after.keys())
        for k in sorted(all_keys):
            b = before.get(k, "<未定义>")
            a = after.get(k, "<未定义>")
            if b != a:
                print(f"  [变化] {k}:")
                # if k == "chunks" and isinstance(a, list):
                #     print(f"    after ({len(a)} 条):")
                #     for i, chunk in enumerate(a):
                #         print(f"      [{i+1}] title: {chunk.get('title', '')}")
                #         content = chunk.get('content', '')
                #         preview = content[:80] + "..." if len(content) > 80 else content
                #         print(f"          content: {preview}")
                # else:
                #     print(f"    before: {_truncate(b)}")
                #     print(f"    after:  {_truncate(a)}")
        print(f"{'='*60}\n")

    # 2. 调用stream(用流式获取每一个节点的处理情况：event事件[节点名字 节点处理后的状态])
    final_state = None
    for event in kb_import__graph_app.stream(init_state):
        for node_name, node_state in event.items():
            # 获取运行前的 state（从上一轮累计的 state）
            prev_state = dict(final_state) if final_state else {}
            print(f"运行节点: {node_name}")
            final_state = node_state

            # 仅对 document_split_node 和 item_name_recognition_node 打印前后对比
            # if node_name in ("document_split_node", "item_name_recognition_node"):
            #     _state_diff(prev_state, final_state, node_name)

    return final_state

if __name__ == '__main__':
    # 1. 初始化日志
    setup_logging()

    # 2. 定义要导入的文件路径
    import_file_path = r"/Users/Minjie_1/Documents/AI/code/my_rag_202605/shopkeeper_brain/docs/万用表RS-12的使用.pdf"  # 或 .md 文件
    file_dir = r"/Users/Minjie_1/Documents/AI/code/my_rag_202605/shopkeeper_brain/docs/output"

    # 3. 执行整个导入流程
    final_state = run_import_graph(import_file_path=import_file_path, file_dir=file_dir)

    def truncate_state(state: dict, max_len: int = 200) -> dict:
        """截断 md_content 字段以便打印"""
        result = dict(state)
        if "md_content" in result and isinstance(result["md_content"], str):
            content = result["md_content"]
            if len(content) > max_len:
                result["md_content"] = content[:max_len] + "..."
        return result

    # print(json.dumps(truncate_state(final_state), indent=2, ensure_ascii=False, default=str))

    # 4.打印图结构（ASCII 可视化）# 1. 单独安装：pip install grandalf 2.(单独安装还出错)  【pydantic：定义数据模型 】pip uninstall gradio  3. 单独安装 pip install grandalf 解决冲突
    # print("-" * 50)
    # print("图结构:")
    # kb_import__graph_app.get_graph().print_ascii()