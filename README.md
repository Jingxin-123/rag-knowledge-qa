# Hybrid-Retrieval RAG Knowledge Base QA

**English** · [简体中文](README.zh-CN.md)

A retrieval-augmented generation system for Chinese document collections. It combines **dense vector search** with **BM25 keyword search**, narrows the candidate set with a **cross-encoder reranker**, and answers through any OpenAI-compatible LLM — with **inline citations** and an explicit **refusal path** when the knowledge base has nothing relevant.

Built on Python 3.10 · LangChain 0.2 · bge-base-zh-v1.5 · bge-reranker-base · FAISS · rank-bm25 · Gradio 4.36

![UI tour](docs/demo.gif)

| Chat | Knowledge base | Upload |
|---|---|---|
| ![Chat](docs/ui-chat.png) | ![Knowledge base](docs/ui-knowledge-base.png) | ![Upload](docs/ui-upload.png) |

> The UI is Chinese-only. The demo corpus shown above is a Java knowledge base (55 documents, 1,694 chunks); the repository ships no documents — you bring your own.

## Why this exists

Most RAG tutorials stop at "embed chunks, retrieve top-k, prompt the model". That works on clean corpora and falls apart on real ones: vector search misses exact identifiers, keyword search misses paraphrase, and the model happily answers from whatever noise landed in the context window.

This project treats retrieval quality as something to **measure**, not assume. Every design choice below is backed by an evaluation harness that runs three controlled configurations so the contribution of each stage can be isolated.

## Features

- **Hybrid retrieval** — dense (bge-base-zh-v1.5 + FAISS) and sparse (BM25) arms fused by min-max normalisation and weighted sum
- **Cross-encoder reranking** — bge-reranker-base narrows 10 candidates to 3
- **Refusal instead of hallucination** — a rerank-score gate rejects out-of-scope questions before the LLM is called
- **Citation tracing** — every answer links back to the retrieved chunks, with source filename and relevance score
- **Streaming answers** with multi-turn sessions (rename, delete, per-collection scope filter)
- **Incremental ingestion** — upload a file or paste text at runtime, with adjustable chunk size and overlap
- **Query cache** — LRU keyed by a context fingerprint, so it invalidates automatically when the knowledge base changes
- **RAGAS evaluation** with a three-way controlled comparison

## Architecture

![Architecture](docs/architecture.svg)

**Ingestion (offline)** — documents are parsed and cleaned, split into 500-character chunks with 50-character overlap at sentence boundaries, embedded with bge-base-zh-v1.5, and persisted as a FAISS index plus a BM25 corpus.

**Query (online)** — a question is embedded and scored against both arms. Each arm's scores are min-max normalised to `[0, 1]`, multiplied by its weight, and summed:

```
score(chunk) = VECTOR_WEIGHT × norm(vector_score) + BM25_WEIGHT × norm(bm25_score)
```

The top 10 fused chunks go to the cross-encoder, which scores each `(question, chunk)` pair directly. Chunks below `RERANK_FILTER_THRESHOLD` are dropped and the top 3 survive. If the best rerank score is below `REJECT_THRESHOLD`, the system returns "no relevant information in the knowledge base" **without calling the LLM at all** — that gate is the only hallucination control in the chain, and it is deliberately separate from the generation step.

## Evaluation

`evaluate/ragas_eval.py` runs three configurations over the same questions:

| Mode | Retrieval | Isolates |
|---|---|---|
| `baseline` | vector only, top 3 | — |
| `hybrid_only` | vector + BM25, top 10 → first 3, no rerank | contribution of hybrid retrieval |
| `optimized` | vector + BM25, top 10 → rerank → top 3 | contribution of reranking |

The test set (`evaluate/test_questions.json`) has 30 questions: 21 answerable from the corpus and 9 deliberately out-of-scope. **Only the 21 in-scope questions are scored by RAGAS** — the out-of-scope ones are used solely to measure refusal accuracy, so that forced answers do not drag down the relevance metrics.

### Results

**2026-11-27** · 21 in-scope + 9 out-of-scope questions · scored by Zhipu GLM (`glm-5.3-flashx`)

| Metric | baseline | optimized | Δ |
|---|---|---|---|
| context_recall | 0.6460 | 0.6526 | +0.66 pp |
| context_precision | 0.9167 | 0.9524 | +3.57 pp |
| faithfulness | 0.9823 | 0.9887 | +0.64 pp |
| answer_relevancy | 0.8153 | 0.9613 | +14.61 pp |
| out-of-scope refusal | n/a | 1.00 (9/9) | — |

Reading these honestly:

- **answer_relevancy (+14.61 pp) is the largest gain.** The baseline retrieves vector-only top 3 with no refusal mechanism, so noisy context pushes the generated answer off-topic. Reranking cleans the context and answers stay on point.
- **context_recall is flat (+0.66 pp).** bge-base-zh already retrieves this corpus well, so BM25's complementary signal is diluted. Hybrid retrieval is not unconditionally better — it depends on how well the embedding model matches the corpus.
- **faithfulness is already near ceiling** in both configurations, because the prompt constrains the model to the supplied context and the score gate filters weak context.
- **The two-variable caveat:** the table above compares `baseline` against `optimized`, which changes retrieval *and* reranking at once. `hybrid_only` is implemented but has not been run yet, so the split between the two stages is currently unmeasured. Run `python evaluate/ragas_eval.py --stage retrieval` to fill it in.

Scores are produced by an LLM judge and consume API quota. **Changing the scoring model invalidates comparison** — always record the test-set size and scoring model alongside the numbers, as `evaluate/result.md` does.

## Quick start

Requires Python 3.10 (dependency ranges are pinned for it). Roughly 2.2 GB of model downloads and 10 GB of free disk on first run.

```powershell
# 1. Environment
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu   # CPU build, avoids Windows DLL issues
pip install -r requirements.txt

# 2. Configure the LLM endpoint
copy .env.example .env
```

Fill in `.env` with any OpenAI-compatible endpoint — the `DEEPSEEK_*` names are historical and carry no vendor meaning:

```ini
# Volcengine Ark
DEEPSEEK_API_KEY=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
DEEPSEEK_MODEL=ep-xxxxxxxx-xxxxx

# or DeepSeek
DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# or Alibaba DashScope (uncomment the DASHSCOPE_* block instead)
```

```powershell
# 3. Put your documents in data\ (PDF / TXT / Markdown)

# 4. Build the index
python src\embedding.py

# 5. Launch the UI
python src\app.py          # or double-click start.bat
```

Then open <http://127.0.0.1:7860>. Evaluation dependencies are optional: `pip install -r requirements-eval.txt`.

## Configuration

Every knob lives in `src/config.py` and is overridable from `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 500 / 50 | chunk length in characters, and overlap |
| `VECTOR_WEIGHT` / `BM25_WEIGHT` | 0.5 / 0.5 | fusion weights for the two retrieval arms |
| `RETRIEVE_TOP_K` | 10 | candidates passed to the reranker |
| `RERANK_TOP_K` | 3 | chunks handed to the LLM |
| `RERANK_FILTER_THRESHOLD` | 0.1 | chunks scoring below this are discarded |
| `REJECT_THRESHOLD` | 0.3 | best rerank score below this triggers refusal |
| `CACHE_ENABLED` / `CACHE_MAX_ITEMS` | 0 / 100 | query cache switch and LRU capacity |
| `HF_HUB_OFFLINE` | unset | set to `1` once models are cached to skip network checks |
| `VECTOR_DIR` | `./vector_db` | index location — **must be an ASCII path** |

`REJECT_THRESHOLD` is the parameter most worth tuning: too high and the system refuses answerable questions, too low and it answers from weak context. Tune it against your own test set rather than trusting the default.

## Project structure

```
.
├── src/
│   ├── config.py            # all tunables, loaded from .env
│   ├── loader.py            # document parsing and cleaning
│   ├── chunker.py           # sentence-boundary-aware chunking
│   ├── embedding.py         # bge embedding + FAISS index (build / incremental / persist)
│   ├── retriever.py         # hybrid retrieval and score fusion
│   ├── reranker.py          # cross-encoder reranking
│   ├── llm_chat.py          # generation, refusal, citation, caching
│   ├── ark_thinking_off.py  # reasoning-effort control and token accounting
│   └── app.py               # Gradio UI (chat / knowledge base / upload)
├── evaluate/
│   ├── ragas_eval.py        # three-way controlled evaluation
│   ├── test_questions.json  # 30 questions (21 in-scope + 9 out-of-scope)
│   └── result.md            # results, methodology and superseded runs
├── ingest_batch.py          # batch ingestion
├── start.bat                # one-click launch on Windows
├── clean_stale.bat          # removes leftovers from pip upgrades in .venv
├── spec.md                  # requirements and acceptance criteria
├── README.zh-CN.md          # Chinese README
└── .env.example             # configuration template
```

## Notes and limitations

- **Frontend versions are a hard constraint.** `gradio 4.36.0` + `fastapi 0.111.0` + `starlette 0.37.2` + `pydantic 2.10.6` must be installed together. Newer combinations crash at startup (API schema generation, and a `TemplateResponse` signature change that makes Gradio report localhost as unreachable). See the comments in `requirements.txt`.
- **FAISS cannot open non-ASCII paths.** If the project lives in a directory with Chinese characters, point `VECTOR_DIR` at an ASCII-only path.
- **Memory.** Both models load on the first query. On an 8 GB machine, ingest no more than ~10 documents at a time.
- **Scanned PDFs are not supported** — PDF text must be selectable.
- **Chunking is character-based** and breaks at sentence boundaries, which suits Chinese. Do not swap in a word-boundary splitter.
- **Measured latency** (1,694 chunks, laptop CPU, no GPU): index load ≈ 0.65 s, hybrid retrieval ≈ 1.0 s including the initial BM25 build. Generation latency depends entirely on the API endpoint.
