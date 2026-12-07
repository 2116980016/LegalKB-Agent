# `results/` 索引：哪个目录是哪个实验

> 每个目录里是 `<策略>.json` + `<策略>.md` + `summary.md`。
> **注意**：`config` 里只记了 `embedding / llm / k_vec / k_bm25 / reranker / dataset`，
> **切块尺寸和融合权重没有记录**，只能靠目录名 + 当时的命令行还原。这是已知的可复现性缺口（见文末）。

## 一、当前应引用的（19 题，bge-small-zh）

评测集：`eval/dataset/gold.jsonl` = **19 条（15 可答 + 4 无据）**

| 目录 | 变量 | 关键结果（hybrid / 各策略） |
|---|---|---|
| `verify/w_1_1` | 权重 **1:1** | hybrid R@3 **93.3%**、MRR **0.872**、68ms ← **最优权重** |
| `verify/w_16_1` | 权重 1.6:1（0.8/0.5） | hybrid 86.7%、0.839 |
| `verify/w_2_1` | 权重 2:1（1.0/0.5） | hybrid 86.7%、0.839 |
| `verify/w_1_0` | 权重 1:0（关 BM25） | 退化为纯向量，86.7%、0.843 |
| `verify/rr_overlap` | 词面重排 | hybrid_rerank 86.7%、MRR **0.711**（有害） |
| `verify/rr_onnx` | cross-encoder 重排 | hybrid_rerank **100%**、MRR **0.922**、**2336ms** |
| `verify/size80` | 切块 80 | vector MRR 0.811，bm25 106ms |
| `verify/size150` | 切块 150（默认） | vector MRR **0.843** |
| `verify/size300` | 切块 300 | vector MRR 0.798 |
| `verify/hash` | 哈希向量基线 | vector 66.7%、MRR 0.583 |
| `after_fix` | 19 题 + 默认配置（0.8/0.2） | 与 `gold19_fix2` 完全一致，用于验证可复现 |

**主线四策略（19 题，默认 0.8/0.2）**：vector 86.7% / 0.843 · bm25 93.3% / 0.811 · hybrid 86.7% / 0.839 · hybrid_rerank 86.7% / 0.839。

## 二、历史目录（**12 题时代**，已被 19 题推翻，仅保留作对照）

| 目录 | 说明 |
|---|---|
| `final` | 12 题主线四策略（vector 100% / 0.958） |
| `llm` | 12 题 + 真实 LLM（dashscope）：引用准确率 100%、拒答 4/4、生成 23–29 s |
| `hash` | 12 题 + 哈希向量（75%） |
| `onnx` | 12 题 + bge ONNX embedding（**reranker=overlap**，不是 onnx 重排，名字有误导） |
| `rerank_onnx` | 12 题 + cross-encoder 重排 |
| `size80` / `size150` / `size300` | 12 题切块对照 |
| `w08` / `w08b` / `w10` / `w100` | 12 题融合权重扫描（`w08b` 与 `w08` 数字相同，是重跑） |
| `gold19` / `gold19_fix` / `gold19_fix2` | 19 题的三次重跑，**数字完全相同**，`gold19_fix2` 为最终版 |

## 三、已知缺口（要修的话）

1. **参数没进 config**：`chunk_size`、`weight_vector`、`weight_bm25` 都没有写进输出 JSON，复现只能靠目录名。建议在 `eval/run.py` 的 `payload["config"]` 里补这三个字段。
2. **目录名不含数据集版本**：`size150` 到底是 12 题还是 19 题，只能从 `n_answerable` 字段反推。
3. **重复目录**：`gold19` / `gold19_fix` / `gold19_fix2` 三份同数字；`w08` / `w08b` 同数字。

## 四、复现命令

```powershell
# 19 题主线
$env:CHILD_SIZE="150"; python -m eval.run --all --llm echo --out-dir results/after_fix

# 权重 1:1
$env:WEIGHT_VECTOR="0.5"; $env:WEIGHT_BM25="0.5"
python -m eval.run --all --llm echo --out-dir results/verify/w_1_1

# cross-encoder 重排
$env:WEIGHT_VECTOR="0.8"; $env:WEIGHT_BM25="0.2"; $env:RERANKER="onnx"
$env:RERANKER_PATH=".models/bge-reranker"
python -m eval.run --all --llm echo --out-dir results/verify/rr_onnx

# 换切块尺寸（务必用独立索引目录，别覆盖 data/index）
$env:CHILD_SIZE="80"; $env:INDEX_DIR="data/index_v80"
python -m scripts.build_index
python -m eval.run --all --llm echo --out-dir results/verify/size80
```
