"""RAGAS 评测脚本（轻量版）

对 Query Pipeline 核心 RAG 能力进行评测：
  检索策略：embedding + HyDE + KG entity 三路 RRF 融合
  生成策略：answer_output prompt 逻辑
  评测指标：faithfulness, answer_correctness, answer_similarity, context_precision, context_recall

跳过：web_search_mcp（联网耗时）、MongoDB（连接超时）
"""

import json
import os
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / "knowledge" / ".env", override=True)

# ---------------------------------------------------------------------------
# 测试数据集（基于 RS-12 使用说明书 chunks）
# ---------------------------------------------------------------------------
EVAL_DATASET = [
    {"user_input": "RS-12 数字万用表如何测量直流电压？",
     "ground_truth": "将功能转盘置于V DC位置，黑色表笔插入COM端口，红色表笔插入V端口，确保极性正确后在显示屏读取电压值。极性颠倒显示负号。注意：正打开或关闭电源时不要进行测量。"},
    {"user_input": "RS-12 万用表测量交流电压的步骤是什么？",
     "ground_truth": "将功能转盘置于V AC位置，黑色表笔插入COM端口，红色表笔插入V端口，接触被测物后在显示屏读取电压值，不断重调功能转盘至低交流电压档位获得高分辨率读数。"},
    {"user_input": "如何用 RS-12 万用表测量电阻？",
     "ground_truth": "将功能转盘置于最高电阻Ω位置，表笔插入COM和Ω端口后接触被测电路，读取显示屏读数后调至最低档位获得高分辨率读数。警告：测量前应断开电源并对电容放电。"},
    {"user_input": "RS-12 万用表电池如何安装？",
     "ground_truth": "1. 断开表笔；2. 拧开电池后盖螺母；3. 正确安装电池（正负极一致）；4. 盖上后盖拧紧螺丝。警告：打开电池后盖前后请勿操作仪表并断开电源。"},
    {"user_input": "RS-12 万用表如何进行短路蜂鸣测试？",
     "ground_truth": "将功能转盘置于Ω位置，表笔插入COM和Ω端口，接触被测物体，电阻小于30Ω时仪表发出蜂鸣，开路时显示屏显示'1'。警告：请勿在接通电源情况下进行在线测试。"},
    {"user_input": "RS-12 万用表如何测试电池？",
     "ground_truth": "表笔插入COM和V端口，选择1.5V或9V电池档位，红色表笔接触电池正极，黑色接触负极后读取数值。评判标准：9V良好>8.2V、较弱7.2~8.2V、坏<7.2V；1.5V良好>1.35V、较弱1.22~1.35V、坏<1.22V。"},
    {"user_input": "RS-12 万用表测量直流电流的步骤是什么？",
     "ground_truth": "黑色表笔插入COM端口，200mA以下用DC mA档和mA端口，10A用10A档和10A端口，断开电路电源后黑色表笔接触负极、红色接触正极，接通电源后读取读数。注意：10A测量时间不超过30秒。"},
    {"user_input": "RS-12 万用表测量直流电压时量程范围有哪些？",
     "ground_truth": "直流电压量程共5档：200mV(0.1mV分辨率)、2000mV(1mV)、20V(0.01V)、200V(0.1V)、600V(1V)。其中200mV~20V精度±(0.5% reading + 2 digits)，200V~600V精度±(0.8% reading + 2 digits)。"},
    {"user_input": "如何更换 RS-12 万用表的保险丝？",
     "ground_truth": "1. 断开表笔；2. 拧开保险丝门螺母；3. 取出废旧保险丝；4. 装入新保险丝（200mA量程用0.2A/250V，10A量程用10A/250V）；5. 盖回后盖拧紧螺钉。警告：打开保险丝门之前断开电源。"},
    {"user_input": "RS-12 万用表的二极管测试如何操作？",
     "ground_truth": "黑色表笔插入COM端口，红色表笔插入V端口，功能转盘置于二极管位置，接触二极管后读取数值。正向电压显示400~700mV，反向显示'1'符号，短路接近0V，开路两种极性显示'1'。"},
    {"user_input": "RS-12 万用表出现 BAT 符号是什么意思？",
     "ground_truth": "显示屏出现'BAT'符号表示电池电压不足，应更换电池。电池型号为9V（NEDA 1604）。更换步骤：断开表笔、拧开电池后盖螺母、正确安装电池（正负极一致）、盖上后盖拧紧螺丝。"},
    {"user_input": "RS-12 万用表测量时出现 OL 符号怎么处理？",
     "ground_truth": "测量时显示屏出现'OL'表明测量值超出所选档位，应改选更高档。另外在低交直流电压档位，若表笔与被测物断开，显示屏可能出现不稳定数值，该现象由高输入灵敏度所致，接通电路后可读到稳定准确的数值。"},
    {"user_input": "RS-12 万用表使用前有哪些安全注意事项？",
     "ground_truth": "1. 勿将测量值超出量程范围；2. 测量高压电路时注意安全防护；3. COM端口电压超过500V时勿进行电压测试；4. 功能开关在电流/电阻/二极管位置时勿连接电路；5. 电阻或二极管测试前放电断电；6. 更换电池或保险丝前关闭电源并取下表笔；7. 未装好电池盖和保险丝盖时请勿使用仪表。"},
    {"user_input": "RS-12 万用表的 HOLD 按键有什么用？",
     "ground_truth": "按下'HOLD'键保持读数，同时出现'HOLD'字符，再次按下'DATA HOLD'键切换至正常操作。"},
    {"user_input": "RS-12 万用表如何开启背光灯？",
     "ground_truth": "按下背光灯键（BACKLIGHT）开启背光灯，再次按下关闭。为节省电池损耗，使用后将旋钮调至'OFF'档。警告：小心触电，高压电流十分危险。"},
]

# ---------------------------------------------------------------------------
# RAG 组件初始化
# ---------------------------------------------------------------------------
def _build_filter_expr(item_names):
    if not item_names:
        return None
    quoted = ", ".join(f'"{v}"' for v in item_names)
    return f"item_name in [{quoted}]"


def _rrf_fuse(*chunk_lists, weights=None, k=60):
    """RRF 融合多路检索结果。"""
    all_chunks = {}
    scores = {}
    for i, chunks in enumerate(chunk_lists):
        w = weights[i] if weights else 1.0
        for rank, chunk in enumerate(chunks):
            cid = chunk.get("id") or chunk.get("pk") or str(i)
            if cid not in all_chunks:
                all_chunks[cid] = chunk
            scores[cid] = scores.get(cid, 0.0) + w * (1.0 / (k + rank))
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [all_chunks[cid] for cid, _ in ranked]


def init_rag():
    from knowledge.utils.embedding_util import generate_hybrid_embeddings
    from knowledge.utils.milvus_util import (
        get_milvus_client, build_hybrid_search_requests, execute_hybrid_search,
    )
    from langchain_openai import ChatOpenAI

    ITEM_NAME = "RS-12 数字万用表"
    COLLECTION = "chunks"
    client = get_milvus_client()

    eval_llm = ChatOpenAI(
        model=os.getenv("LLM_DEFAULT_MODEL", "qwen-flash"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE"),
        temperature=0.1,
    )

    def hyde_generate(query: str) -> str:
        prompt = (
            "你是一个RS-12数字万用表的使用指南。请根据以下用户问题，"
            "生成一段准确、详细的技术性回答，作为检索参考文档。\n\n"
            f"用户问题：{query}\n\n假设性回答："
        )
        resp = eval_llm.invoke(prompt)
        return resp.content if hasattr(resp, 'content') else str(resp)

    def hybrid_search(query: str, top_k: int = 10) -> list:
        """执行一路混合检索（稠密+稀疏）"""
        dense, sparse = generate_hybrid_embeddings([query])["dense"][0], generate_hybrid_embeddings([query])["sparse"][0]
        reqs = build_hybrid_search_requests(
            dense_vector=dense,
            sparse_vector=sparse,
            dense_search_params={"metric_type": "IP"},
            sparse_search_params={"metric_type": "IP"},
            filter_expr=_build_filter_expr([ITEM_NAME]),
            top_k=top_k,
        )
        res = execute_hybrid_search(
            client=client, collection_name=COLLECTION,
            search_requests=reqs, ranker_weights=(0.5, 0.5),
            normalize_score=True, top_k=top_k,
            output_fields=["chunk_id", "content", "item_name"],
        )
        return res[0] if res else []

    def retrieve(query: str) -> list:
        # 普通向量检索
        normal = hybrid_search(query, top_k=5)
        # HyDE 检索
        hyde_doc = hyde_generate(query)
        hyde_q = f"{query} {hyde_doc}"
        hyde_chunks = hybrid_search(hyde_q, top_k=5)
        # KG 实体检索（按 item_name 查 chunks collection）
        kg_chunks = hybrid_search(ITEM_NAME, top_k=5)
        # RRF 融合
        return _rrf_fuse(normal, hyde_chunks, kg_chunks, weights=[1.0, 1.0, 0.7])

    def generate(query: str, contexts: list) -> str:
        ctx_text = "\n\n".join(
            f"【文档 {i+1}】{c.get('content', '')}" for i, c in enumerate(contexts)
        )
        prompt = (
            "你是一个RS-12数字万用表的技术支持助手，基于以下检索到的文档内容，"
            "准确、完整地回答用户问题。如果文档中没有相关信息，请如实说明。\n\n"
            f"【检索文档】\n{ctx_text}\n\n"
            f"【用户问题】{query}\n\n【回答】"
        )
        resp = eval_llm.invoke(prompt)
        return resp.content if hasattr(resp, 'content') else str(resp)

    return retrieve, generate


# ---------------------------------------------------------------------------
# RAGAS 评测
# ---------------------------------------------------------------------------
def run_ragas_evaluation():
    from ragas import EvaluationDataset
    from ragas.evaluation import evaluate
    from ragas.metrics._faithfulness import Faithfulness
    from ragas.metrics._answer_correctness import AnswerCorrectness
    from ragas.metrics._answer_similarity import SemanticSimilarity
    from ragas.metrics._context_precision import ContextPrecision
    from ragas.metrics._context_recall import ContextRecall
    from datasets import Dataset
    from langchain_openai import ChatOpenAI

    print("=" * 70)
    print("RAGAS 评测 — RS-12 数字万用表 RAG Pipeline（轻量版）")
    print("=" * 70)

    print("\n[1/4] 初始化 Embedding + Milvus + LLM...")
    retrieve, generate = init_rag()
    print("      就绪")

    questions = [d["user_input"] for d in EVAL_DATASET]
    ground_truths = [d["ground_truth"] for d in EVAL_DATASET]
    answers = []
    contexts_list = []

    print(f"\n[2/4] 执行 RAG 推断（共 {len(questions)} 题）...")
    for i, q in enumerate(questions):
        print(f"      [{i+1:2d}/{len(questions)}] {q[:50]}...", flush=True)
        try:
            chunks = retrieve(q)
            contexts_list.append(chunks)
            answer = generate(q, chunks)
            answers.append(answer)
            print(f"              -> 检索 {len(chunks)} 个 chunks，生成 {len(answer)} 字答案", flush=True)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"      [ERROR] {e}", flush=True)
            answers.append(f"[ERROR] {e}")
            contexts_list.append([])

    print(f"\n[3/4] 构造 Dataset 并运行 RAGAS 评测（5 个指标）...")
    eval_ds = Dataset.from_dict({
        "user_input": questions,
        "ground_truth": ground_truths,
        "response": answers,
        "retrieved_contexts": [[c.get("content", "") for c in ctxs] for ctxs in contexts_list],
    })
    dataset = EvaluationDataset(eval_ds)

    eval_llm = ChatOpenAI(
        model=os.getenv("LLM_DEFAULT_MODEL", "qwen-flash"),
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE"),
        temperature=0.1,
    )

    metrics = [
        Faithfulness(),
        AnswerCorrectness(),
        SemanticSimilarity(),
        ContextPrecision(),
        ContextRecall(),
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=eval_llm,
        column_map={
            "user_input": "user_input",
            "ground_truth": "ground_truth",
            "response": "response",
            "retrieved_contexts": "retrieved_contexts",
        },
        show_progress=True,
    )
    score_df = result.to_pandas()

    print(f"\n{'='*70}")
    print("评测完成！")
    print("-" * 70)
    pdf = score_df.to_pandas()
    print(pdf.to_string(index=False))
    print("-" * 70)

    output_path = PROJECT_ROOT / "knowledge" / "docs" / "output" / "ragas_evaluation_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = {
        "summary": {col: float(pdf[col].mean()) for col in pdf.columns},
        "details": pdf.to_dict(orient="records"),
        "questions": questions,
        "answers": answers,
        "contexts": [[c.get("content", "") for c in ctxs] for ctxs in contexts_list],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至: {output_path}")
    print("=" * 70)

    return result


if __name__ == "__main__":
    import nest_asyncio; nest_asyncio.apply()
    run_ragas_evaluation()
