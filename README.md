# rag-doc-qa

一个面向垂直领域文档的 RAG 问答系统：支持 PDF / DOCX / TXT / Markdown 导入，使用「向量检索 + BM25 + RRF 融合」的混合检索，回答必须带可追溯的引用来源，检索置信度不足时主动拒答。提供 FastAPI 后端、Streamlit 前端、评估脚本、pytest 测试与 Docker / CI 配置。

> 默认通过任意 OpenAI-compatible Chat Completions 接口调用外部大模型，不部署本地 LLM；embedding 默认使用本地轻量 ONNX 模型 `all-MiniLM-L6-v2`（384 维），不产生 embedding API 费用。

[![CI](https://github.com/<your-name>/rag-doc-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-name>/rag-doc-qa/actions/workflows/ci.yml)

> 徽章链接中的 `<your-name>` 请在发布到 GitHub 后替换为实际仓库地址。

## 功能特性

- 文档解析：Markdown（按标题识别章节）、TXT、PDF（pypdf）、DOCX（python-docx，标题样式转为 Markdown 标题）
- 切块：按章节 + 段落切分，默认 `chunk_size=800` 字符、`overlap=100`，切块函数为纯函数
- 向量化：可切换 `local`（ONNX Runtime + tokenizers，默认 `all-MiniLM-L6-v2`，384 维，无 torch 依赖；中文语料建议 `Xenova/bge-small-zh-v1.5`，512 维，CLS pooling）、`openai_compatible`、`fake`（离线确定性向量）
- 混合检索：向量 Top-10 + BM25 Top-10，RRF（k=60）融合后返回 Top-K，返回三路分数
- 引用：引用来源完全由程序根据检索片段 metadata 构造，不信任 LLM 编造
- 拒答：检索为空或最高向量相似度低于阈值时，在调用 LLM **之前**直接拒答
- 降级：LLM 调用失败或引用编号越界时，可降级为抽取式回答（`degraded=true`）；关闭降级则返回 502
- 工程化：FastAPI + Pydantic 接口、Streamlit UI、评估脚本、pytest（离线）、Docker Compose、GitHub Actions

## 架构

```mermaid
flowchart LR
    U[Streamlit UI] -->|POST /ingest| API[FastAPI]
    U -->|POST /query| API
    API --> P[文档解析<br/>md/txt/pdf/docx]
    P --> C[切块<br/>章节 + 800/100]
    C --> E[EmbeddingProvider]
    C --> B[BM25 索引]
    E --> V[(Chroma 向量库)]
    Q[问题] --> R[HybridRetriever]
    V -->|向量 Top-10| R
    B -->|BM25 Top-10| R
    R -->|RRF k=60 融合 Top-K| G{最高向量分<br/>是否达到阈值?}
    G -->|否| X[拒答<br/>不调用 LLM]
    G -->|是| L[LLM 生成<br/>引用编号校验]
    L -->|失败或引用越界| F{允许降级?}
    F -->|是| EX[Extractive 抽取式回答]
    F -->|否| ERR[502 错误]
    L --> A[回答 + 程序构造的引用]
    EX --> A
```

## 目录结构

```text
rag-doc-qa/
├── src/rag_doc_qa/
│   ├── __init__.py
│   ├── config.py            # 环境变量配置（不硬编码密钥）
│   ├── schemas.py           # Pydantic 数据结构
│   ├── text_utils.py        # 中英文轻量分词（BM25 / fake embedding 共用）
│   ├── chunking.py          # 章节识别 + 纯函数切块
│   ├── ingest.py            # 文档解析、上传落盘、切块
│   ├── embeddings.py        # local / openai_compatible / fake
│   ├── vector_store.py      # Chroma / InMemory 向量库
│   ├── retriever.py         # BM25 + 向量 + RRF
│   ├── llm.py               # OpenAI-compatible / fake / failing
│   ├── generator.py         # LLM 生成、引用校验、extractive 降级
│   ├── pipeline.py          # 流水线装配、拒答、降级
│   └── api.py               # FastAPI 接口
├── ui/app.py                # Streamlit 前端
├── eval/
│   ├── run_eval.py          # 评估脚本（dry-run / live）
│   └── questions.jsonl      # 30 条评估问题（含 6 条应拒答）
├── data/sample_docs/        # 3 份中文制度文档
├── tests/                   # pytest（全部离线）
├── .github/workflows/ci.yml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
└── README.md
```

## 快速开始

### 1. 配置环境

虚拟环境建议放在**项目目录之外**，避免把依赖和缓存混入仓库：

```bash
# Linux / macOS
python3.11 -m venv ~/.venvs/rag-doc-qa
source ~/.venvs/rag-doc-qa/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# Windows PowerShell（本仓库本地验证使用该路径）
python -m venv E:\venvs\rag-doc-qa
E:\venvs\rag-doc-qa\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt

cp .env.example .env             # 填入真实 Key；.env 已被 gitignore
```

> 首次使用 `EMBEDDING_PROVIDER=local` 会下载 ONNX 模型。国内网络无法直连 HuggingFace 时，先在 `.env` 设置 `HF_ENDPOINT=https://hf-mirror.com`；带宽有限可把 `EMBEDDING_ONNX_FILE` 设为 `onnx/model_quint8_avx2.onnx`（约 22 MB，需 CPU 支持 AVX2）。处理中文语料时建议设置 `EMBEDDING_MODEL=Xenova/bge-small-zh-v1.5`、`EMBEDDING_POOLING=cls`；模型下载受限时可用 `EMBEDDING_LOCAL_DIR` 指向手动下载的模型目录。

`.env` 关键项（完整见 `.env.example`）：

```dotenv
LLM_PROVIDER=openai_compatible
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_MODEL=deepseek-chat
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=all-MiniLM-L6-v2
REFUSAL_MIN_VECTOR_SCORE=0.25
TOP_K=5
FALLBACK_TO_EXTRACTIVE=true
```

### 2. 启动 API

```bash
# Linux / macOS
PYTHONPATH=src uvicorn rag_doc_qa.api:app --host 0.0.0.0 --port 8000

# Windows PowerShell
$env:PYTHONPATH="src"; uvicorn rag_doc_qa.api:app --host 0.0.0.0 --port 8000
```

- 接口文档：<http://localhost:8000/docs>
- 健康检查：<http://localhost:8000/health>

### 3. 启动 UI

```bash
# 另一个终端
API_BASE_URL=http://localhost:8000 streamlit run ui/app.py
```

Windows PowerShell：

```powershell
$env:API_BASE_URL="http://localhost:8000"; streamlit run ui/app.py
```

### 4. 运行测试

```bash
python -m pytest -q
python -m compileall src ui eval
```

测试默认使用 `EMBEDDING_PROVIDER=fake`、`LLM_PROVIDER=fake`，不访问网络、不下载模型。

## Docker Compose 一键启动

```bash
cp .env.example .env    # 填入 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
docker compose up --build
```

- API：<http://localhost:8000>（端口 8000）
- UI：<http://localhost:8501>（端口 8501）
- `./data` 挂载到容器 `/app/data`，上传文件与向量库持久化
- `docker-compose.yml` 不包含任何真实 Key，只通过 `${OPENAI_API_KEY}` 等变量从 `.env` 注入
- 镜像构建会先安装 CPU 版 torch，首次构建体积与耗时较大，属预期

## API 示例

### POST /ingest

```bash
curl -X POST "http://localhost:8000/ingest" \
  -F "file=@data/sample_docs/leave_policy.md"
```

```json
{
  "doc_id": "0f3c1a9b7d21",
  "source": "leave_policy.md",
  "chunks": 8,
  "status": "indexed",
  "message": null
}
```

### POST /query

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "年假有多少天？", "top_k": 5}'
```

```json
{
  "answer": "员工累计工作满 1 年不满 10 年的，年休假为 5 天[1]。",
  "refused": false,
  "citations": [
    {
      "source": "leave_policy.md",
      "section": "年假",
      "chunk_id": "0f3c1a9b7d21#0000",
      "text": "员工累计工作满 1 年不满 10 年的，年休假 5 天……"
    }
  ],
  "retrieved": [
    {
      "source": "leave_policy.md",
      "section": "年假",
      "chunk_id": "0f3c1a9b7d21#0000",
      "text": "员工累计工作满 1 年不满 10 年的，年休假 5 天……",
      "vector_score": 0.6123,
      "bm25_score": 8.4211,
      "fusion_score": 0.032787
    }
  ],
  "generator": "openai_compatible",
  "degraded": false
}
```

> 上面的 JSON 仅示意字段结构，数值不是评估结果。

### GET /documents

```bash
curl "http://localhost:8000/documents"
```

## 评估方法与结果

### 评估方法

- 数据：`data/sample_docs/` 下 3 份中文制度文档；`eval/questions.jsonl` 共 30 条问题，其中 24 条可回答、6 条明显超出文档范围（`should_refuse=true`）
- 指标定义：
  - `retrieval_hit@5`：可回答问题的 `expected_doc` 是否出现在 Top-5 检索来源中
  - `citation_doc_accuracy`：非拒答回答的引用中是否包含 `expected_doc`
  - `refusal_accuracy`：应拒答问题中，系统拒答的比例
  - `answer_has_citation_rate`：非拒答回答中带引用的比例
- 输出：`eval/report.json`，包含 `mode`、`provider`、`model`、`degraded`、`summary`、`per_question`

### 运行评估

有 API Key（真实模式）：

```bash
python eval/run_eval.py \
  --docs-dir data/sample_docs \
  --questions eval/questions.jsonl \
  --out eval/report.json \
  --embedding-provider local \
  --llm-provider openai_compatible
```

本地 ONNX embedding + 抽取式（本次实际运行的组合）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
export EMBEDDING_MODEL=Xenova/bge-small-zh-v1.5
export EMBEDDING_POOLING=cls
export EMBEDDING_MAX_LENGTH=512
python eval/run_eval.py \
  --docs-dir data/sample_docs \
  --questions eval/questions.jsonl \
  --out eval/report.json \
  --embedding-provider local \
  --llm-provider extractive \
  --refusal-threshold 0.57
```

Windows PowerShell 把 `export` 换成 `$env:XXX="..."`。若 `hf_hub_download` 被镜像配额限制，可先用 `curl -L` 下载模型文件，然后设置 `EMBEDDING_LOCAL_DIR` 指向包含 `onnx/` 与 `tokenizer.json` 的目录。

无 API Key（dry-run，仅验证流程）：

```bash
python eval/run_eval.py \
  --docs-dir data/sample_docs \
  --questions eval/questions.jsonl \
  --out eval/report.json \
  --embedding-provider fake \
  --llm-provider extractive
```

dry-run 的 `mode` 为 `dry-run`，指标只用于验证流程，**不能**当作 `openai_compatible` 的真实效果。

### 实际结果

两组真实运行（2026-12-19，`eval/report.json` 为第二组）：

| 指标 | dry-run（fake embedding + extractive） | 本地 ONNX（bge-small-zh + extractive） | live（local + openai_compatible） |
| --- | --- | --- | --- |
| retrieval_hit@5 | 1.0000（24/24） | 1.0000（24/24） | 待运行 |
| citation_doc_accuracy | 1.0000（19/19） | 1.0000（24/24） | 待运行 |
| refusal_accuracy | 0.6667（4/6） | 1.0000（6/6） | 待运行 |
| answer_has_citation_rate | 1.0000（19/19） | 1.0000（24/24） | 待运行 |

**本地 ONNX 运行配置（来自 `eval/report.json`）**：

- `mode=dry-run`（LLM 用 extractive，不调用外部 API）
- `embedding=local`，模型 `Xenova/bge-small-zh-v1.5`（ONNX，512 维，CLS pooling，`max_length=512`，从本地目录加载）
- `llm=extractive`，`model=-`，`degraded_any=false`
- `top_k=5`、`chunk_size=800`、`chunk_overlap=100`、`refusal_min_vector_score=0.57`
- 30 条问题全部完成：24 条可回答全部回答，6 条应拒答全部拒答

**为什么阈值是 0.57**：默认 `REFUSAL_MIN_VECTOR_SCORE=0.25` 只是通用起点。BGE-zh 在样例语料上的分数分布为：可回答问题的最高向量分最低 0.585，应拒答问题的最高向量分最高 0.551，因此本次评估用 0.57 作为分界（`--refusal-threshold 0.57`）。该阈值是在同一批评估问题上校准的，存在乐观偏差；真实业务应使用独立验证集校准。

**dry-run（fake）误差分析**：

- 5 条可回答问题被误拒：自驾出差补贴、住宿费发票抬头、婚假天数、请假提前时长、密码长度。fake embedding 只按字面 token 重叠计算相似度，阈值 0.25 下部分表述差异较大的问题落在阈值以下。
- 2 条应拒答问题未被拒答：「公司年会什么时候举办？」「公司今天的股价是多少？」。它们与制度文本共享「公司」等常见 token，fake 向量相似度超过了阈值。
- 以上偏差来自 fake 哈希向量，不代表本地 ONNX 模型的效果。

**未运行的部分（如实记录）**：本机没有可用的 `OPENAI_API_KEY`，`local (BGE) + openai_compatible` 组合未实跑，表格保持「待运行」，未填写任何推测或编造的数字。运行环境为 Python 3.9.13（本机无 3.11），`python -m pytest -q` 结果为 `42 passed`。

## 关键设计决策

1. **为什么混合检索**：向量检索擅长语义近似，但对制度编号、金额、专有名词等精确匹配不敏感；BM25 对关键词精确命中强但不懂同义表达。RRF 只依赖排名、不需要分数归一化，融合稳定且参数少（k=60）。
2. **为什么默认接 OpenAI-compatible API 而不是本地 LLM**：项目定位是求职展示与轻量部署，本地 7B 级模型对显存和冷启动要求高；OpenAI-compatible 协议被 DeepSeek、通义千问兼容模式、Groq、Together、SiliconFlow 等广泛支持，换供应商只改环境变量。同时 embedding 保持本地，避免额外 API 费用。
3. **为什么测试用 fake provider**：CI 必须离线、快速、确定性。`FakeEmbeddingProvider` 用哈希词袋生成稳定向量，`FakeLLM` 返回固定文本，可以在不下载模型、不访问网络的情况下覆盖切块、检索、拒答、降级与引用校验。
4. **为什么需要拒答**：垂直领域文档问答最危险的不是答错，而是编造。检索置信度不足时强行让 LLM 回答会放大幻觉；在调用 LLM 之前拒答，既保证可靠性，也避免无效 token 消耗。
5. **为什么引用由程序构造**：LLM 可能编造文档名、章节或页码。本项目只把 Top-K 片段传给 LLM，并在返回后校验 `[n]` 编号范围；对外输出的 `citations` 全部来自检索片段的 metadata（source / section / chunk_id / text），从机制上杜绝伪造引用。
6. **为什么本地 embedding 用 ONNX 而不是 sentence-transformers**：sentence-transformers 依赖 torch，Windows CPU wheel 约 241 MB，在本次环境（约 45–60 kB/s）下无法在合理时间内完成安装。改为 onnxruntime + tokenizers 直接加载 ONNX 模型（完整版 86 MB，量化版 22 MB），接口与 `EMBEDDING_PROVIDER=local` 语义保持不变；模型仍从 HuggingFace 下载，可通过 `HF_ENDPOINT=https://hf-mirror.com` 使用镜像。中文样例评估使用 `Xenova/bge-small-zh-v1.5`（512 维、CLS pooling），因为默认的 `all-MiniLM-L6-v2` 是英文模型，中文应拒答与可回答问题的相似度分数不可分。

## 成本说明

- 默认**只调用 LLM API**，不部署本地大模型；embedding 使用本地 ONNX 模型（默认 `all-MiniLM-L6-v2`，中文语料可用 `bge-small-zh-v1.5`），零 embedding API 费用。
- 控制 token 的旋钮：
  - `TOP_K`：传给 LLM 的片段数量（默认 5）
  - `LLM_MAX_TOKENS`：回答长度上限（默认 512）
  - `REFUSAL_MIN_VECTOR_SCORE`：置信度阈值（默认 0.25），提前拒答可避免无效调用
  - `CHUNK_SIZE` / `CHUNK_OVERLAP`：影响检索片段粒度与上下文长度
- 常见 OpenAI-compatible 配置示例（**不要把真实 Key 写进代码或仓库**，只放 `.env`）：

| 服务 | OPENAI_BASE_URL | OPENAI_MODEL 示例 |
| --- | --- | --- |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| 通义千问兼容模式 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.1-8b-instant` |
| SiliconFlow | `https://api.siliconflow.cn/v1` | `Qwen/Qwen2.5-7B-Instruct` |

## 已知局限

- **扫描版 PDF 无 OCR**：pypdf 只能提取文本层，扫描件会解析失败并返回 400，需先做 OCR。
- **跨文档多跳问题**：Top-K 片段来自单一检索轮次，复杂比较/汇总类问题容易漏召回，需要多轮检索或查询改写。
- **表格解析有限**：DOCX 表格按行拼接为文本，PDF 表格结构可能丢失，影响金额、指标类问答。
- **章节识别依赖 Markdown 标题**：TXT 与 PDF 没有标题结构时统一归入「正文」，引用中的章节信息较弱。
- **LLM 失败会降级**：开启 `FALLBACK_TO_EXTRACTIVE=true` 时，LLM 超时/限流/引用越界会降级为抽取式回答，并标记 `degraded=true`；关闭后接口返回 502。
- **阈值依赖 embedding 模型**：`REFUSAL_MIN_VECTOR_SCORE` 的合适取值与模型、语料相关，换模型后需要重新校准。
- **本地验证环境与模型选择**：本机仅有 Python 3.9.13（无 3.11），代码按 3.9 语法编写，`pytest` 42 项全部通过；Dockerfile 与 CI 使用 Python 3.11，本机无 Docker，未实跑容器。Chroma 已用 fake embedding 完成端到端冒烟（3 份样例文档各 8 个片段入库、提问返回带章节引用），本地 ONNX embedding 已实跑评估；`openai_compatible` 因无 API Key 未验证。默认 `all-MiniLM-L6-v2` 是英文模型，实测中文应拒答问题与可回答问题的最高向量分高度重叠（0.574–0.815 vs 0.519–0.834），不适合中文语料；中文请改用 `Xenova/bge-small-zh-v1.5`（512 维、CLS pooling）并按语料校准拒答阈值（本次为 0.57）。

## 下一步改进

1. 增加查询改写与多轮检索，改善跨文档、多跳问题。
2. 引入 reranker（如 bge-reranker）在 RRF 后精排。
3. 增加 OCR（如 PaddleOCR）与表格结构化解析。
4. 为检索与拒答阈值增加离线校准脚本，按语料自动选择阈值。
5. 增加按文档/租户隔离的向量库命名空间与权限控制。
6. 在 CI 中加入评估回归（fake provider 下指标不低于基线）。

## 测试与 CI

```bash
# 全部离线
EMBEDDING_PROVIDER=fake LLM_PROVIDER=fake FALLBACK_TO_EXTRACTIVE=true python -m pytest -q

# 语法编译检查
python -m compileall src ui eval
```

CI（`.github/workflows/ci.yml`）在 Python 3.11 上执行：安装依赖 → `pytest -q` → `compileall`，并强制 `EMBEDDING_PROVIDER=fake`、`LLM_PROVIDER=fake`，保证不联网、不下载模型。
