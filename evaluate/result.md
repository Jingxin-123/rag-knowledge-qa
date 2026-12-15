# 评估结果记录

> 规则：每次运行 `py -3.10 evaluate\ragas_eval.py` 后，把原始数值、测试集规模、评分模型与运行日期追加写入本文件。
> 引用本项目数据时以本文件为准，不引用已作废的运行。

## 测试集

`evaluate/test_questions.json`，共 30 条：库内 21 条（覆盖 Java 基础 / 集合 / 并发 / JVM / IO / 新特性，附要点答案）+ 库外 9 条（与技术文档无关，应触发拒答）。

- 库内 21 条进入 RAGAS 打分。
- 库外 9 条不进入 RAGAS 打分，只统计拒答准确率——避免"被迫硬答"污染相关性指标。

## 指标口径

| 指标 | 看什么 |
|---|---|
| context_recall | 该召回的内容召回全了没有 |
| context_precision | 召回的块里真正相关的占多少 |
| faithfulness | 答案是否严格依据上下文、有无编造 |
| answer_relevancy | 答案与问题是否切题 |

- 评分由 RAGAS 调用大模型完成，会消耗 API 额度；同一组样本换评分模型，分数不可直接比较。
- `baseline` / `hybrid_only` 两组没有重排分，代理分数置 1.0 以关闭拒答，保证三组只比较上下文质量与生成质量；拒答能力由 `optimized` 组单独体现。

## 当前有效结果

**2026-11-27**｜测试集：库内 21 条 + 库外 9 条｜评分模型：智谱 GLM（`glm-5.3-flashx`）

| 指标 | baseline<br>仅向量 Top3 | optimized<br>混合 Top10 + 重排 Top3 | 差异 |
|---|---|---|---|
| context_recall | 0.6460 | 0.6526 | +0.0066 |
| context_precision | 0.9167 | 0.9524 | +0.0357 |
| faithfulness | 0.9823 | 0.9887 | +0.0064 |
| answer_relevancy | 0.8153 | 0.9613 | +0.1461 |
| 库外拒答准确率 | -（无拒答机制） | 1.00（9/9） | - |

> token 用量：检索两指标 73784（LLM 调用 51 次）；生成两指标 74472（LLM 调用 51 次）。

### 怎么读这组数

- **answer_relevancy +14.61pp 是最大增益**：baseline 只有向量 Top3，上下文噪声大，LLM 答案容易跑偏；重排精筛后上下文干净，答案切题度明显提升。
- **context_precision +3.57pp**：重排过滤掉无关块，精度上升。
- **context_recall 基本持平（+0.66pp）**：bge-base-zh 对 Java 语义的向量召回本身已经很强，BM25 的互补增益被稀释。这说明混合检索的收益不是无条件的，取决于向量模型与语料的匹配度。
- **faithfulness 两组均 >0.98**：Prompt 硬约束 + 拒答机制下，忠实度已接近天花板。
- **库外 9 题全部正确拒答**，无编造。

### 已知局限

当前结果只有 `baseline` 与 `optimized` 两组，**两个变量（混合检索、重排）同时变化**，因此无法判断增益具体来自哪一环。`ragas_eval.py` 已支持第三组 `hybrid_only`（混合检索不重排），补跑后可得：

- `baseline` → `hybrid_only` 的差异 = 混合检索的贡献
- `hybrid_only` → `optimized` 的差异 = 重排的贡献

补跑命令：

```powershell
py -3.10 evaluate\ragas_eval.py --stage retrieval
```

## 历史运行记录（不作为引用依据）

<details>
<summary>2026-11-27 首次运行（已作废）</summary>

| 指标 | baseline | optimized | 差异 |
|---|---|---|---|
| context_recall | 0.4667 | 0.5360 | +0.0693 |
| context_precision | 0.8750 | 0.9314 | +0.0564 |
| 库外拒答准确率 | -（无拒答机制） | 1.00（9/9） | - |

> token 用量：LLM 调用 156 次｜prompt 0｜completion 0｜合计 0 token

**作废原因**：本次运行的 token 统计全部为 0（统计未生效），且 baseline 的 context_recall（0.4667）与同日第二次运行（0.6460）相差 0.18，两次结果不具可比性。引用时一律使用上面"当前有效结果"一节。

</details>

<details>
<summary>2026-10-09 首轮评估（已作废）</summary>

因「基线拒答判定 bug（`rerank_score` 缺失 → 全量误拒答）」产生失真数据，已作废清理。修复基线逻辑（基线不设拒答、仅对比上下文质量）后重跑。

</details>
