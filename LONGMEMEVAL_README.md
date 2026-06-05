# mem0 + LongMemEval + DeepSeek 评估框架

本项目基于 [mem0](https://github.com/mem0ai/mem0) 开源记忆层，为 [LongMemEval](https://github.com/xiaowu0162/LongMemEval) 长程记忆基准测试增加了完整的评估流水线，并深度集成了 **DeepSeek API** 与细粒度的 **Token / 时间 / 数据流追踪**。

---

## 核心改动

### 1. DeepSeek LLM 支持 `response_callback`（Token 追踪）

原生 mem0 的 `OpenAILLM` 支持 `response_callback` 用于监控 API 响应，但 `DeepSeekLLM` 缺失此能力。

- `mem0/configs/llms/deepseek.py` — 新增 `response_callback` 配置项
- `mem0/llms/deepseek.py` — 在 `generate_response()` 返回前触发 callback，捕获 `usage.prompt_tokens / completion_tokens / total_tokens`

### 2. Mem0Profiler — 阶段级性能与数据流追踪器

`evaluation/utils/mem0_profiler.py` 包装了 mem0 的核心操作，自动记录：

| 阶段 | 追踪内容 |
|------|---------|
| `memory.add` | 输入 messages 数量/字符数 → 提取出的 memories 数量、内容、event 类型 |
| `memory.search` | query 文本 → 检索结果数量、score、metadata |
| `llm.answer` | question + context → 生成答案、prompt/completion tokens、耗时 |

每个阶段都会记录：
- **Latency**（毫秒级）
- **Token 消耗**（通过 callback 累加）
- **数据快照**（输入/输出的结构化摘要，便于分析数据流）

### 3. LongMemEval 端到端评估脚本

`evaluation/run_longmemeval.py` 实现了完整的评估流水线：

```
对每个 question:
  ① 将该 question 的所有 haystack_sessions 逐个 memory.add() 存入 mem0
  ② 用 question 做 memory.search() 检索相关记忆
  ③ 把检索结果 + question 发给 DeepSeek 生成答案
  ④ 评估 Retrieval Recall 与 QA Accuracy
  ⑤ 删除该 question 的所有记忆（保证问题间隔离）
  ⑥ 增量保存结果到 JSON
```

**技术栈**：
- **LLM**：DeepSeek (`deepseek-chat` 等)
- **Embedding**：HuggingFace 本地模型（默认 `all-MiniLM-L6-v2`，无需额外 API Key）
- **Vector Store**：FAISS（纯本地文件，无需启动 Qdrant/Chroma 服务）
- **History**：SQLite（本地）

---

## 快速开始

### 环境准备

```bash
# 1. 克隆并安装 mem0（包含本项目的核心改动）
git clone <你的仓库地址>
cd mem0
pip install -e .

# 2. 安装评估额外依赖
pip install sentence-transformers faiss-cpu huggingface_hub
```

### 下载数据集

```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='xiaowu0162/longmemeval-cleaned',
    filename='longmemeval_s_cleaned.json',
    repo_type='dataset',
    local_dir='./evaluation/data'
)
"
```

### 运行评估

```bash
export DEEPSEEK_API_KEY=sk-xxxxxxxx

# 快速测试 10 题
python evaluation/run_longmemeval.py \
    --dataset evaluation/data/longmemeval_s_cleaned.json \
    --output evaluation/results/longmemeval_mem0.json \
    --limit 10 \
    --top_k 10

# 完整评估 500 题
python evaluation/run_longmemeval.py \
    --dataset evaluation/data/longmemeval_s_cleaned.json \
    --output evaluation/results/longmemeval_mem0.json \
    --top_k 10
```

### 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dataset` | 必填 | LongMemEval JSON 路径 |
| `--output` | `evaluation/results/longmemeval_mem0.json` | 结果输出路径 |
| `--top_k` | `10` | 检索记忆条数 |
| `--limit` | `None` | 只跑前 N 题（调试用） |
| `--deepseek_model` | `deepseek-chat` | DeepSeek 模型名 |
| `--embedder_provider` | `huggingface` | `huggingface` 或 `openai` |
| `--embedder_model` | `all-MiniLM-L6-v2` | Embedding 模型名 |
| `--embedding_dims` | `384` | 向量维度（需和模型匹配） |

---

## 结果解读

运行结束后，`evaluation/results/longmemeval_mem0.json` 中每条记录包含：

```json
{
  "question_id": "e47becba",
  "question": "What degree did I graduate with?",
  "stages": [
    {
      "name": "memory.add",
      "latency_ms": 2450.0,
      "tokens": {"prompt": 1842, "completion": 312, "total": 2154},
      "data_before": {"message_count": 2, "total_chars": 342, "sample": "..."},
      "data_after": {"result_count": 3, "memories": ["..."], "events": ["ADD", "ADD", "ADD"]}
    },
    {
      "name": "memory.search",
      "latency_ms": 120.0,
      "data_before": {"query": "What degree did I graduate with?"},
      "data_after": {"result_count": 10, "memories": ["..."], "scores": [0.912, 0.887]}
    },
    {
      "name": "llm.answer",
      "latency_ms": 1800.0,
      "tokens": {"prompt": 2450, "completion": 18, "total": 2468},
      "data_before": {"context_memory_count": 10, "context_chars": 3200},
      "data_after": {"answer": "Business Administration"}
    }
  ],
  "total_tokens": {"prompt": 4292, "completion": 330, "total": 4622},
  "total_latency_ms": 4370.0,
  "evaluation": {
    "question_type": "single-session-user",
    "ground_truth": "Business Administration",
    "generated_answer": "Business Administration",
    "retrieval_recall": true,
    "exact_match": true,
    "contains_answer": true
  }
}
```

控制台还会打印汇总报告：
- **Retrieval Recall@K**：正确答案所在 session 是否被检索到
- **Exact Match / Contains Match**：生成答案与标准答案的匹配度
- **各 question type 的细分统计**
- **平均耗时与总 Token 消耗**

---

## 数据流说明

| 阶段 | 输入 | 内部处理 | 输出 |
|------|------|---------|------|
| `memory.add` | `messages`（原始对话） | LLM 提取 facts → Embedding → FAISS Insert + SQLite History | 提取的记忆列表（含 `memory`, `event`, `id`） |
| `memory.search` | `query`（问题文本） | Embedding → FAISS 相似度搜索 | top-k 记忆（含 `memory`, `score`, `metadata`） |
| `llm.answer` | `question + retrieved memories` | DeepSeek Chat Completions | 生成答案文本 |

---

## 文件变更清单

```
mem0/configs/llms/deepseek.py   + response_callback 配置
mem0/llms/deepseek.py           + callback 触发逻辑
evaluation/utils/mem0_profiler.py   新增：阶段级追踪器
evaluation/run_longmemeval.py       新增：LongMemEval 评估脚本
LONGMEMEVAL_README.md               新增：本说明文档
```

---

## 致谢

- [mem0ai/mem0](https://github.com/mem0ai/mem0) — 开源记忆层
- [xiaowu0162/LongMemEval](https://github.com/xiaowu0162/LongMemEval) — LongMemEval 基准测试
- [DeepSeek](https://deepseek.com/) — LLM API
