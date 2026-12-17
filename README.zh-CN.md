# 混合检索 RAG 知识库问答系统

**简体中文** ｜ [English](README.md)

面向中文文档集合的检索增强生成（RAG）系统：用**稠密向量检索**与 **BM25 关键词检索**双路召回，
再用 **cross-encoder 重排**收窄候选集，最后交给任意兼容 OpenAI 的大模型作答——回答带**行内引用**，
知识库里没有相关内容时走明确的**拒答**路径。

技术底座：Python 3.10 · LangChain 0.2 · bge-base-zh-v1.5 · bge-reranker-base · FAISS · rank-bm25 · Gradio 4.36

![界面演示](docs/demo.gif)

| 问答 | 知识库 | 上传 |
|---|---|---|
| ![问答](docs/ui-chat.png) | ![知识库](docs/ui-knowledge-base.png) | ![上传](docs/ui-upload.png) |

> 界面仅支持中文。上图演示语料是一个 Java 知识库（55 篇文档、1,694 个 chunk）；仓库本身不附带文档，需要自行准备。

## 为什么做这个

多数 RAG 教程止步于「切块、检索 top-k、拼进提示词」。这在干净语料上能跑，放到真实语料上就散：
向量检索漏掉精确标识符，关键词检索漏掉改写，而模型会愉快地从落进上下文窗口的噪声里编答案。

本项目把检索质量当成**要测量的东西**，而不是默认成立的前提。下面的每个设计取舍都配了一套评估脚本：
同一批问题跑三组对照配置，把每一环的贡献单独拆出来。

## 功能

- **混合检索**：稠密（bge-base-zh-v1.5 + FAISS）与稀疏（BM25）两路按 min-max 归一化后加权融合
- **cross-encoder 重排**：bge-reranker-base 把 10 个候选收窄到 3 个
- **拒答而不是编造**：重排分阈值把关，库外问题在调用大模型之前就被拒掉
- **引用溯源**：每个回答都能回链到被检索到的 chunk，附来源文件名与相关度分数
- **流式作答**，支持多轮会话（重命名、删除、按知识库范围过滤）
- **增量入库**：运行时上传文件或粘贴文本，chunk 大小与重叠可调
- **查询缓存**：按上下文指纹做键的 LRU，知识库变化时自动失效
- **RAGAS 评估**，三组对照

## 架构

![架构图](docs/architecture.svg)

**入库（离线）**：文档解析、清洗后按句边界切成 500 字符的 chunk（重叠 50 字符），
用 bge-base-zh-v1.5 编码，落盘为 FAISS 索引加一份 BM25 语料。

**查询（在线）**：问题编码后分别与两路打分，每路分数先 min-max 归一化到 `[0, 1]`，乘权重后相加：

```
score(chunk) = VECTOR_WEIGHT × norm(vector_score) + BM25_WEIGHT × norm(bm25_score)
```

融合后的前 10 个 chunk 交给 cross-encoder，对每个 `(问题, chunk)` 直接打分。
低于 `RERANK_FILTER_THRESHOLD` 的丢掉，取前 3 个。如果最高重排分低于 `REJECT_THRESHOLD`，
系统直接返回「知识库暂无相关信息」，**完全不调用大模型**——这道闸门是整条链路里唯一的幻觉控制，
并且刻意与生成步骤分开。

## 评估

`evaluate/ragas_eval.py` 在同一批问题上跑三组配置：

| 组别 | 检索方式 | 用来隔离 |
|---|---|---|
| `baseline` | 仅向量，Top 3 | — |
| `hybrid_only` | 向量 + BM25，Top 10 → 取前 3，不重排 | 混合检索的贡献 |
| `optimized` | 向量 + BM25，Top 10 → 重排 → Top 3 | 重排的贡献 |

测试集（`evaluate/test_questions.json`）共 30 题：21 题库内有答案，9 题刻意在库外。
**只有 21 道库内题进入 RAGAS 打分**，库外题只用来统计拒答准确率，避免「被迫硬答」把相关性指标拉低。

### 结果

**2026-11-27** · 21 道库内 + 9 道库外 · 评分模型：智谱 GLM（`glm-5.3-flashx`）

| 指标 | baseline | optimized | Δ |
|---|---|---|---|
| context_recall | 0.6460 | 0.6526 | +0.66 pp |
| context_precision | 0.9167 | 0.9524 | +3.57 pp |
| faithfulness | 0.9823 | 0.9887 | +0.64 pp |
| answer_relevancy | 0.8153 | 0.9613 | +14.61 pp |
| 库外拒答 | 不适用 | 1.00（9/9） | — |

如实解读：

- **answer_relevancy（+14.61 pp）收益最大。** baseline 只取向量 Top 3 且没有拒答机制，噪声上下文把生成的答案带偏；重排清洗上下文后，答案保持切题。
- **context_recall 基本持平（+0.66 pp）。** bge-base-zh 对这个语料的向量召回本身已经够好，BM25 的互补信号被稀释。混合检索不是无条件更好，取决于向量模型与语料的匹配程度。
- **faithfulness 两组都已接近上限**，因为提示词硬约束模型只能依据给定上下文，分数闸门又滤掉了弱上下文。
- **两个变量的提醒**：上表是 `baseline` 对 `optimized`，检索与重排同时变了。`hybrid_only` 已实现但还没跑，所以两环各自贡献多少目前没有数据。补跑命令：`python evaluate/ragas_eval.py --stage retrieval`。

分数由 LLM 评判，会消耗 API 额度。**换评分模型后前后数字不可比**——引用时务必连同测试集规模与评分模型一起写，`evaluate/result.md` 就是这么做的。

## 快速开始

需要 Python 3.10（依赖区间按它锁定）。首次运行要下载约 2.2 GB 模型，并预留 10 GB 磁盘空间。

```powershell
# 1. 环境
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # CPU 版，避开 Windows DLL 问题
pip install -r requirements.txt

# 2. 配置大模型接口
copy .env.example .env
```

在 `.env` 里填任意兼容 OpenAI 的接口——`DEEPSEEK_*` 只是历史命名，不代表厂商：

```ini
# 火山方舟
DEEPSEEK_API_KEY=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
DEEPSEEK_MODEL=ep-xxxxxxxx-xxxxx

# 或 DeepSeek
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# 或阿里云百炼（改用 DASHSCOPE_* 一段，取消注释即可）
```

```powershell
# 3. 把文档放进 data\（PDF / TXT / Markdown）

# 4. 建索引
python src\embedding.py

# 5. 启动界面
python src\app.py          # 或双击 start.bat
```

然后打开 <http://127.0.0.1:7860>。评估依赖是可选的：`pip install -r requirements-eval.txt`。

## 配置项

所有开关都在 `src/config.py`，可用 `.env` 覆盖。

| 变量 | 默认值 | 作用 |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500 / 50 | chunk 字符长度与重叠 |
| `VECTOR_WEIGHT` / `BM25_WEIGHT` | 0.5 / 0.5 | 两路检索的融合权重 |
| `RETRIEVE_TOP_K` | 10 | 送进重排器的候选数 |
| `RERANK_TOP_K` | 3 | 交给大模型的 chunk 数 |
| `RERANK_FILTER_THRESHOLD` | 0.1 | 低于此分的 chunk 直接丢弃 |
| `REJECT_THRESHOLD` | 0.3 | 最高重排分低于此值触发拒答 |
| `CACHE_ENABLED` / `CACHE_MAX_ITEMS` | 0 / 100 | 查询缓存开关与 LRU 容量 |
| `HF_HUB_OFFLINE` | 未设置 | 模型缓存好之后设 `1`，跳过联网检查 |
| `VECTOR_DIR` | `./vector_db` | 索引目录，**必须是 ASCII 路径** |

`REJECT_THRESHOLD` 最值得调：太高会拒掉本该回答的问题，太低会拿弱上下文硬答。
请用你自己的测试集调，别信默认值。

## 项目结构

```
.
├── src/
│   ├── config.py            # 全部可调参数，从 .env 加载
│   ├── loader.py            # 文档解析与清洗
│   ├── chunker.py           # 按句边界切块
│   ├── embedding.py         # bge 向量 + FAISS 索引（构建 / 增量 / 持久化）
│   ├── retriever.py         # 混合检索与分数融合
│   ├── reranker.py          # cross-encoder 重排
│   ├── llm_chat.py          # 生成、拒答、引用、缓存
│   ├── ark_thinking_off.py  # reasoning effort 控制与 token 统计
│   └── app.py               # Gradio 界面（问答 / 知识库 / 上传）
├── evaluate/
│   ├── ragas_eval.py        # 三组对照评估
│   ├── test_questions.json  # 30 题（21 库内 + 9 库外）
│   └── result.md            # 结果、方法与已作废的运行记录
├── ingest_batch.py          # 批量入库
├── start.bat                # Windows 一键启动
├── clean_stale.bat          # 清理 .venv 里 pip 升级残留
├── spec.md                  # 需求与验收标准
├── README.zh-CN.md          # 中文 README（本文）
└── .env.example             # 配置模板
```

## 注意事项与局限

- **前端版本是硬约束。** `gradio 4.36.0` + `fastapi 0.111.0` + `starlette 0.37.2` + `pydantic 2.10.6` 必须一起装。更新组合会在启动时崩溃（API schema 生成报错，以及 `TemplateResponse` 签名变化让 Gradio 误报 localhost 不可达）。详见 `requirements.txt` 里的注释。
- **FAISS 打不开非 ASCII 路径。** 项目放在含中文的目录时，把 `VECTOR_DIR` 指向纯 ASCII 路径。
- **内存。** 两个模型在第一次查询时才加载。8 GB 机器上一次入库别超过约 10 篇文档。
- **不支持扫描版 PDF**，PDF 文本必须可选中。
- **切块按字符**，在句边界断开，适合中文。不要换成按词边界的切分器。
- **实测延迟**（1,694 个 chunk，笔记本 CPU，无 GPU）：索引加载约 0.65 s，混合检索约 1.0 s（含首次构建 BM25）。生成延迟完全取决于接口。
