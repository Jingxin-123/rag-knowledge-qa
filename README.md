# 基于 LangChain 的混合检索中文知识库问答系统

Python 3.10 + LangChain + bge 中文向量/重排 + FAISS + rank_bm25 + Gradio

把本地 PDF / TXT / Markdown 文档做成"可问答的知识库"：文档入库后，用**向量语义检索 + BM25 关键词检索**双路混合召回，经 **bge-reranker 重排**精筛 Top3 后交给大模型作答，答案带**引用溯源**，库外问题自动**拒答**不编造，并提供 **RAGAS 量化评估**与三组对照实验。

## 项目结构

```
.
├── data/                     # 知识库原始文档（PDF / TXT / Markdown），自行放入
├── src/
│   ├── config.py             # 全局配置（从 .env 读取，含全部可调参数）
│   ├── loader.py             # 文档加载与清洗（PDF 逐页、去噪声、标点归一化）
│   ├── chunker.py            # 文本分块（500/50，段落边界优先，可调）
│   ├── embedding.py          # bge-base-zh 向量化 + FAISS 索引（构建/增量/持久化）
│   ├── retriever.py          # 混合检索（向量 + BM25，归一化加权融合）
│   ├── reranker.py           # bge-reranker 重排（Top10 → Top3）
│   ├── llm_chat.py           # 问答生成、拒答、溯源（流式）
│   ├── ark_thinking_off.py   # LLM 调用补丁（思考控制 + token 统计）
│   └── app.py                # Gradio 前端（问答/知识库/上传三页）
├── evaluate/
│   ├── ragas_eval.py         # RAGAS 评估（三组对照）
│   ├── test_questions.json   # 测试集：30 条（库内 21 + 库外 9）
│   └── result.md             # 评估结果记录
├── vector_db/                # FAISS 索引与元数据（运行时自动生成）
├── ingest_batch.py           # 批量入库脚本
├── start.bat                 # Windows 一键启动
├── clean_stale.bat           # 清理 .venv 中 pip 升级残留目录
├── requirements.txt          # 核心依赖
├── requirements-eval.txt     # 评估依赖（可选）
├── spec.md                   # 需求与验收标准
└── .env.example              # 配置模板
```

## 快速开始（Windows）

### 1. 创建虚拟环境并安装依赖

需要 Python 3.10（依赖版本按 3.10 锁定，其他版本可能不兼容）。

```powershell
cd <项目目录>

py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> 评估功能按需安装：`pip install -r requirements-eval.txt`
>
> 首次运行会自动下载 bge 向量/重排模型（共约 2.2G）。`src/config.py` 已默认走
> Hugging Face 镜像；模型缓存到本机后，在 `.env` 里设 `HF_HUB_OFFLINE=1` 可跳过联网校验、加快加载。

### 2. 配置 API Key

```powershell
copy .env.example .env
```

编辑 `.env`，三选一填写（变量名沿用 `DEEPSEEK_*` 前缀，但可指向任何 OpenAI 兼容接口）：

```
# 方式一：火山方舟（Key 为 UUID 格式，接入点 ID 在控制台"在线推理"里创建）
DEEPSEEK_API_KEY=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
DEEPSEEK_MODEL=ep-xxxxxxxx-xxxxx

# 方式二：DeepSeek 官方（key 以 sk- 开头）
DEEPSEEK_API_KEY=sk-你的key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

### 3. 放入知识库文档

把要问答的 PDF / TXT / Markdown 文档复制到 `data\` 目录。内存有限的机器建议一次不超过 10 份。

### 4. 构建索引（入库）

```powershell
python src\embedding.py
```

看到 `入库完成：N 页文档 → M 个文本块` 即成功。

### 5. 启动问答界面

```powershell
python src\app.py
```

或直接双击 `start.bat`。看到 `Running on local URL: http://127.0.0.1:7860` 后，用浏览器打开该地址（不会自动弹出），三个页面：

| 页面 | 功能 |
|---|---|
| 问答 | 输入问题 → 流式答案 + 引用溯源（命中块原文、来源文档、相关度） |
| 知识库 | 已入库文档列表、块数量、清空知识库 |
| 上传 | 上传新文档或粘贴文本，可临时调 chunk_size/overlap 后入库 |

## 常用操作

| 操作 | 命令 |
|---|---|
| 重新入库（更换知识库） | `python src\embedding.py` |
| 批量入库 | `python ingest_batch.py` |
| 单模块自测 | `python src\loader.py` / `chunker.py` / `retriever.py` / `reranker.py` / `llm_chat.py` |
| 跑评估对比实验 | `python evaluate\ragas_eval.py`（先装 requirements-eval.txt） |
| 停服务 | 关闭浏览器标签 + 在终端按 `Ctrl+C` |

## 评估

```powershell
python evaluate\ragas_eval.py                      # 四指标 × 三组对照
python evaluate\ragas_eval.py --stage retrieval    # 只跑检索两指标（最省 token）
python evaluate\ragas_eval.py --modes baseline,optimized   # 只跑指定对照
```

三组对照用于隔离两个变量：

| 组 | 检索方式 | 相对上一组的差异说明 |
|---|---|---|
| `baseline` | 仅向量 Top3 | — |
| `hybrid_only` | 混合检索 Top10 取前 3，不重排 | 混合检索（向量 + BM25）的贡献 |
| `optimized` | 混合检索 Top10 + 重排 Top3 | 重排的贡献 |

结果、测试集口径与已知局限见 [`evaluate/result.md`](evaluate/result.md)。

## 性能参考（1694 块语料，无 GPU 笔记本实测）

> 环境：bge-base-zh / bge-reranker 本地 CPU 推理，LLM 走 API。

| 环节 | 实测耗时 | 说明 |
|---|---|---|
| 加载向量索引（1694 块） | ~0.65s | FAISS 本地加载 |
| 混合检索（向量 + BM25） | ~1.0s | 首次含 BM25 构建，稳态更快 |

## 参数调优

全部集中在 `src/config.py` 与 `.env`：

- `CHUNK_SIZE / CHUNK_OVERLAP`：分块大小与重叠
- `VECTOR_WEIGHT / BM25_WEIGHT`：向量与关键词两路的融合权重
- `RETRIEVE_TOP_K / RERANK_TOP_K`：粗召回数量与精筛数量
- `REJECT_THRESHOLD`：拒答阈值，过高漏答、过低幻觉，需在测试集上调优
- `RERANK_FILTER_THRESHOLD`：重排过滤阈值
- `CACHE_ENABLED / CACHE_MAX_ITEMS`：查询缓存开关与容量（LRU；缓存键含上下文指纹，知识库更新后自动失效）

## 注意事项

- **前端版本组合（硬约束）**：gradio 4.36.0 + fastapi 0.111.0 + starlette 0.37.2 + pydantic 2.10.6 必须成套使用。
  gradio 4.44 与新版 fastapi/starlette/pydantic 组合存在启动即崩的兼容问题（详见 requirements.txt 注释），
  单独升级任何一个都可能起不来。
- **FAISS 不支持中文路径**：若项目放在含中文的目录下，需在 `.env` 里把 `VECTOR_DIR` 指到纯英文路径。
- **内存控制**：两个模型同时加载内存占用较高，8G 机器建议一次入库不超过 10 份文档。
- **中文分块**：按字符切分、在句子边界断开（已在 chunker 中处理），不要按英文词边界切。
- **版本锁**：requirements 已锁版本范围，LangChain 升级可能破坏链路，升级前先备份。
- **评估口径**：RAGAS 由大模型打分，会消耗 API 额度；换评分模型后分数不可直接比较，测试集规模与评分模型需与结论一起记录。
- **扫描件**：PDF 需为文本型（可复制文字），扫描件不在支持范围。
