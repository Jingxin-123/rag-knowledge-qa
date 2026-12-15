"""RAGAS 量化评估：三组对照实验。

对照设计（隔离两个变量）：
  baseline    仅向量检索 Top3（无重排）
  hybrid_only 混合检索 Top10 取前 3（无重排）  -> 相对 baseline 的差异 = 混合检索的贡献
  optimized   混合检索 Top10 + 重排 Top3      -> 相对 hybrid_only 的差异 = 重排的贡献

用法：py -3.10 evaluate\\ragas_eval.py [选项]
  不带参数            -> 跑全部四指标 + 全部三组
  --stage retrieval   -> 只跑检索两指标（context_recall / context_precision），最省 token
  --stage generation  -> 只跑生成两指标（faithfulness / answer_relevancy）
  --modes baseline,optimized
                      -> 只跑指定对照（想省 token 时用，注意缺 optimized 会无法统计拒答率）

前置：
1. 已运行 python src/embedding.py 完成入库
2. 已安装评估依赖：py -3.10 -m pip install -r requirements-eval.txt
3. .env 已配置 API Key（评估由大模型打分，会消耗 API 额度）

说明：
- 库外问题不进入 RAGAS 打分（只统计拒答准确率），避免"被迫硬答"污染相关性指标
- baseline / hybrid_only 无重排分，代理分数置 1.0 关闭拒答，保证三组口径一致
- 全程统计 token 用量，跑完打印预算报告

输出：指标对比结果 + token 用量，追加写入 evaluate/result.md。
"""
import datetime
import json
import os
import sys
from pathlib import Path

# 让脚本能 import src 模块（evaluate/ 的上级目录是项目根）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 必须先装好 LLM 调用补丁（思考控制 + token 统计），再 import 任何会创建 ChatOpenAI 的模块
import src.ark_thinking_off as _ark  # noqa: E402
_ark.install()

from langchain_community.embeddings import HuggingFaceEmbeddings  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from datasets import Dataset  # noqa: E402
from ragas import evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import (  # noqa: E402
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.config import EVAL_DIR, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, EMBEDDING_MODEL  # noqa: E402
from src.embedding import EmbeddingIndex  # noqa: E402
from src.llm_chat import REJECT_MESSAGE, LLMChat  # noqa: E402
from src.reranker import Reranker  # noqa: E402
from src.retriever import HybridRetriever  # noqa: E402

# 指标分组
RETRIEVAL_METRICS = [context_recall, context_precision]
GENERATION_METRICS = [faithfulness, answer_relevancy]
ALL_METRICS = [context_recall, context_precision, faithfulness, answer_relevancy]

METRIC_NAMES = {
    "context_recall": "context_recall",
    "context_precision": "context_precision",
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
}


MODES = {
    "baseline": "仅向量 Top3",
    "hybrid_only": "混合检索 Top10→Top3（不重排）",
    "optimized": "混合检索 Top10 + 重排 Top3",
}


def load_questions() -> list[dict]:
    fp = os.path.join(EVAL_DIR, "test_questions.json")
    with open(fp, "r", encoding="utf-8") as f:
        return json.load(f)["questions"]


def build_samples(mode: str, questions: list[dict]) -> list[dict]:
    """按模式生成评估样本。

    baseline    ：仅向量检索 Top3（无重排）
    hybrid_only ：混合检索 Top10 取前 3（无重排）——用于隔离「混合检索」本身的贡献
    optimized   ：混合检索 Top10 + 重排 Top3

    三组对照的意义：baseline → hybrid_only 的差异来自混合检索（向量 + BM25 融合），
    hybrid_only → optimized 的差异来自重排。只比 baseline 和 optimized 会把两个变量
    混在一起，无法判断增益究竟来自哪一环。

    baseline 与 hybrid_only 都没有重排分，代理分数置 1.0 以关闭拒答，
    保证三组都只比较上下文质量与生成质量，拒答能力单独由 optimized 体现。
    """
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode}，可选 {list(MODES)}")

    index = EmbeddingIndex()
    index.load()
    retriever = HybridRetriever(index)
    reranker = Reranker()
    llm = LLMChat()

    samples = []
    for item in questions:
        q = item["question"]
        if mode == "baseline":
            contexts = index.search(q, k=3)
            for c in contexts:
                c["rerank_score"] = 1.0
        elif mode == "hybrid_only":
            contexts = retriever.retrieve(q, top_k=10)[:3]
            for c in contexts:
                c["rerank_score"] = 1.0
        else:
            contexts = reranker.rerank(q, retriever.retrieve(q, top_k=10), top_k=3)
        answer, _rejected, _sources = llm.answer(q, contexts, stream=False)
        samples.append(
            {
                "question": q,
                "answer": answer,
                "contexts": [c["text"] for c in contexts],
                "ground_truth": item.get("ground_truth", ""),
                "in_kb": item.get("in_kb", True),
            }
        )
    return samples


def rejection_accuracy(samples: list[dict]) -> tuple[float, int, int]:
    """库外问题拒答准确率：预期回答包含拒答语。"""
    out_kb = [s for s in samples if not s["in_kb"]]
    if not out_kb:
        return 1.0, 0, 0
    hit = sum(1 for s in out_kb if REJECT_MESSAGE in s["answer"])
    return hit / len(out_kb), hit, len(out_kb)


def parse_metrics() -> list:
    """解析命令行参数，决定跑哪些指标。"""
    if "--stage" in sys.argv:
        idx = sys.argv.index("--stage")
        stage = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else ""
        if stage == "retrieval":
            print("模式：只跑检索两指标（context_recall / context_precision）")
            return RETRIEVAL_METRICS
        elif stage == "generation":
            print("模式：只跑生成两指标（faithfulness / answer_relevancy）")
            return GENERATION_METRICS
        else:
            print(f"未知 --stage 值：{stage}，回退为全量四指标")
            return ALL_METRICS
    print("模式：全量四指标")
    return ALL_METRICS


def parse_modes() -> list[str]:
    """解析 --modes 参数，默认跑全部三组。"""
    if "--modes" in sys.argv:
        idx = sys.argv.index("--modes")
        raw = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else ""
        modes = [m.strip() for m in raw.split(",") if m.strip()]
        unknown = [m for m in modes if m not in MODES]
        if unknown:
            print(f"未知模式 {unknown}，可选 {list(MODES)}；回退为全部三组")
            return list(MODES)
        if "optimized" not in modes:
            print("提示：未包含 optimized，拒答准确率将无法统计")
        return modes
    return list(MODES)


def run() -> None:
    metrics = parse_metrics()
    metric_label = [m.name for m in metrics]
    modes = parse_modes()

    questions = load_questions()
    in_kb = [q for q in questions if q.get("in_kb", True)]
    print(f"测试集：共 {len(questions)} 条（库内 {len(in_kb)} 条进入 RAGAS 评估）")
    print(f"对照模式：{[MODES[m] for m in modes]}")

    samples_by_mode: dict[str, list[dict]] = {}
    for i, mode in enumerate(modes, 1):
        print(f"[{i}/{len(modes)}] 生成样本：{MODES[mode]} ...")
        samples_by_mode[mode] = build_samples(mode, questions)

    llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            base_url=LLM_BASE_URL,
            temperature=0,
            request_timeout=180,
            max_retries=3,
        )
    )
    emb = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
    )

    scores: dict[str, dict[str, float]] = {}
    for mode in modes:
        print(f"RAGAS 打分（{MODES[mode]}）指标：{metric_label} ...")
        ds = Dataset.from_list([s for s in samples_by_mode[mode] if s["in_kb"]])
        res = evaluate(ds, metrics=metrics, llm=llm, embeddings=emb)
        scores[mode] = {name: float(res[name]) for name in metric_label}

    rej = {mode: rejection_accuracy(samples_by_mode[mode]) for mode in modes}

    today = datetime.date.today().isoformat()
    header = " | ".join(MODES[m] for m in modes)
    lines = [
        f"\n## {today}（测试集：库内 {len(in_kb)} 条，库外 {len(questions) - len(in_kb)} 条；"
        f"指标：{', '.join(metric_label)}；评分模型：{LLM_MODEL}）\n",
        f"| 指标 | {header} |",
        "|---" * (len(modes) + 1) + "|",
    ]
    for name in ["context_recall", "context_precision", "faithfulness", "answer_relevancy"]:
        if name not in metric_label:
            continue
        lines.append(f"| {name} | " + " | ".join(f"{scores[m][name]:.4f}" for m in modes) + " |")
    if "context_recall" in metric_label:  # 拒答准确率随检索指标一起记录
        cells = []
        for m in modes:
            if m == "optimized":
                cells.append(f"{rej[m][0]:.2f}（{rej[m][1]}/{rej[m][2]}）")
            else:
                cells.append("-（无拒答机制）")
        lines.append("| 库外拒答准确率 | " + " | ".join(cells) + " |")
    lines.append(f"\n> token 用量：{_ark.usage_report()}")
    lines.append("")

    result_path = os.path.join(EVAL_DIR, "result.md")
    with open(result_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n" + "\n".join(lines))
    print(f"\n结果已追加写入 {result_path}（保留原始数值，引用时以本文件为准）")


if __name__ == "__main__":
    run()
