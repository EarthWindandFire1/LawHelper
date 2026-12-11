# LargeLawHelper Backend

LargeLawHelper is a legal question-answering and multi-turn case assessment project built on Qwen3. It combines intent classification, query rewriting, FAISS + BM25 hybrid retrieval, BGE reranking, SFT/DPO adapters, and persistent conversation memory.

**A complete model inference deployment requires an NVIDIA GPU with at least 32 GB of VRAM.** Longer conversations, higher generation limits, and running retrieval models on the GPU may require additional memory. Browsing the frontend and running the offline flow tests do not require a GPU.

## Project Links

- Backend repository: https://github.com/EarthWindandFire1/LawHelper
- Latest standalone frontend: https://github.com/EarthWindandFire1/legal-portal
- Hosted frontend: https://earthwindandfire1.github.io/legal-portal/
- Model weights: https://huggingface.co/MichaeY/LawHelper-models/tree/main

The hosted frontend does not run the models. It requires a running HTTPS backend with the appropriate CORS configuration.

## Features

- Classifies incoming messages before processing legal questions.
- Uses conversation history to interpret follow-up messages and incomplete statements.
- Asks targeted follow-up questions when important facts are missing.
- Rewrites questions for retrieval.
- Combines FAISS semantic retrieval and BM25 keyword retrieval.
- Reranks retrieved material with a BGE reranker.
- Generates answers using a Qwen3-8B model with SFT/DPO adapters.
- Returns reference material alongside the answer.
- Saves conversation history to local files and supports session restoration.
- Provides a built-in web interface and an optional Vue frontend.
- Supports cross-origin access from the project's GitHub Pages frontend.

## 1. Environment Requirements

Recommended deployment environment:

| Component | Requirement or recommendation |
| --- | --- |
| Operating system | Linux / Ubuntu recommended |
| Python | Python 3.10 or 3.11 recommended |
| GPU | NVIDIA GPU with at least 32 GB of VRAM |
| System memory | At least 32 GB recommended |
| Disk space | At least 50 GB available recommended |
| PyTorch | CUDA-enabled installation compatible with the NVIDIA driver |
| Git | Git and Git LFS |
| Node.js | Version 22.12+ when using the Vue frontend |
| npm | Required only for the Vue frontend |

The model collection is approximately 26 GiB. Dependencies, retrieval indexes, download caches, and runtime files require additional disk space.

The commands below use Linux and Python 3.11 as an example. Install Git, Git LFS, and Python's `venv` support before proceeding.

## 2. Download the Code and Retrieval Indexes

```bash
git lfs install
git clone https://github.com/EarthWindandFire1/LawHelper.git
cd LawHelper
git lfs pull
git lfs fsck
```

The following retrieval files are distributed through Git LFS:

```text
rag/bm25_index.pkl
rag/faiss_chunks.pkl
rag/faiss_index.bin
```

Do not assume that downloading a source ZIP from GitHub also downloads the actual LFS objects. A small LFS pointer file is not a usable retrieval index.

If `git lfs pull` fails, resolve the network, authentication, or LFS quota issue before starting the backend.

## 3. Install Python Dependencies

Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install CUDA-enabled PyTorch and the project dependencies:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
```

The example above uses the CUDA 12.4 PyTorch wheel and requires a compatible NVIDIA driver.

If your cloud environment already provides a working CUDA-enabled PyTorch installation, you can use that environment and install the remaining dependencies from `requirements.txt`. For other CUDA configurations, follow the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

Check whether PyTorch can access the GPU:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU detected')"
```

`requirements.txt` specifies dependency version ranges. It is not a fully locked environment verified across every GPU platform.

### Windows environment setup

On Windows, create the environment with:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Run the installation commands from the project root. Linux is recommended for full GPU inference deployment.

## 4. Download Model Weights

Run the following from the project root:

```bash
hf download MichaeY/LawHelper-models --repo-type model --local-dir ./models
```

If access requires authentication, run:

```bash
hf auth login
```

Model weights are distributed through Hugging Face and are not committed to this GitHub repository. Cloning the source code does not download the models.

The expected directory structure is:

```text
LawHelper/
├── README.md
├── requirements.txt
├── rag_round.py
├── rag_backend.py
├── intent_eval.py
├── intent_eval_backend.py
├── rag_frontend.html
├── intent_frontend.html
├── test_rag_round.py
├── models/
│   ├── qwen3-8b/
│   ├── qwen3-0.6b/
│   ├── bge-large-zh-v1.5/
│   ├── bge-reranker-large/
│   ├── sft_lora/
│   │   └── checkpoint-18000/
│   └── dpo_lora/
│       └── checkpoint-150/
├── rag/
│   ├── bm25_index.pkl
│   ├── faiss_chunks.pkl
│   └── faiss_index.bin
├── nlp/
│   ├── legal-portal/
│   └── ...
└── presentation/
```

Do not introduce an extra `models/models/` directory.

### Main files and directories

| Path | Purpose |
| --- | --- |
| `rag_round.py` | Recommended entry point for multi-turn conversations, session memory, and CORS support |
| `rag_backend.py` | Shared model, retrieval, and HTTP implementation; also provides a single-turn entry point |
| `intent_eval.py` | Intent classification and query rewriting functions imported by the backend |
| `intent_eval_backend.py` | Legacy standalone intent service |
| `rag_frontend.html` | Built-in legal Q&A page; the multi-turn entry point replaces its script |
| `intent_frontend.html` | Web interface for the standalone intent service |
| `test_rag_round.py` | Offline tests using mocked model behavior |
| `requirements.txt` | Python dependency ranges |
| `models/` | Model weights downloaded separately from Hugging Face |
| `rag/` | Retrieval indexes distributed through Git LFS |
| `nlp/legal-portal/` | Vue frontend version included in this local project |
| `nlp/` Python files | Preserved backend copies; use the root-level entry points for this guide |
| `presentation/` | Project presentation files |

The Python copies under `nlp/` depend on adjacent resources and are not a self-contained deployment directory. All backend commands in this guide use the root-level files.

The retrieval indexes contain pickle data. Load indexes only from trusted sources.

## 5. Start the Multi-Turn Backend

From the project root, with the Python environment activated:

```bash
python rag_round.py --host 127.0.0.1 --port 6008 --intent-tokenizer ./models/qwen3-0.6b --retrieval-device cpu --max-new-tokens 8192
```

Wait for the models and adapters to finish loading. Once the server reports that it has started, open:

**http://127.0.0.1:6008/**

This is the backend's built-in chat interface. Node.js is not required to use it.

The multi-turn backend loads the intent model directly. You do not need to start the separate intent HTTP service first.

Do not open the HTML files by double-clicking them. Access them through the running server.

### Cloud deployment

To accept connections through a cloud platform's port forwarding or reverse proxy, use:

```bash
python rag_round.py --host 0.0.0.0 --port 6008 --intent-tokenizer ./models/qwen3-0.6b --retrieval-device cpu --max-new-tokens 8192
```

Map the platform's public HTTPS endpoint to the internal `6008` port.

Use the public URL supplied by the cloud platform in your browser. `0.0.0.0` is a server bind address, not a public website address.

Restart the Python service after changing backend code.

### Adapter modes

The default mode is:

```text
--mode sft_dpo
```

This mode:

1. Loads the answer base model.
2. Loads and merges the SFT adapter.
3. Loads the DPO adapter.

Use this mode when the DPO adapter was trained on the merged SFT base.

If your DPO training continued updating the same SFT adapter, use:

```text
--mode dpo
```

This avoids applying SFT twice. Choose the mode based on how your adapters were trained.

### Common startup parameters

| Parameter | Purpose |
| --- | --- |
| `--host` | Server bind address; defaults to `127.0.0.1` |
| `--port` | Server port; defaults to `6008` |
| `--base-model` | Answer base model directory; defaults to `models/qwen3-8b` |
| `--intent-model` | Intent model or adapter directory |
| `--intent-base-model` | Overrides the base model when the intent model is an adapter |
| `--intent-tokenizer` | Explicit tokenizer directory for the intent model |
| `--sft-lora` | SFT adapter directory |
| `--dpo-lora` | DPO adapter directory |
| `--mode` | Adapter loading mode: `sft_dpo` or `dpo` |
| `--rag-dir` | Retrieval index directory; defaults to `rag/` |
| `--retrieval-device cpu` | Runs retrieval models on the CPU to reduce GPU memory use |
| `--max-new-tokens 8192` | Maximum number of new tokens generated for the final answer |
| `--context-k` | Number of retrieved reference passages; defaults to `5` |
| `--context-chars` | Maximum characters per reference passage; defaults to `1800` |

View all available options with:

```bash
python rag_round.py --help
```

### Answer length

The current code defaults to a large generation limit of `40960` when no override is supplied. The startup commands in this guide explicitly set:

```text
--max-new-tokens 8192
```

This is a token limit, not a character or word limit. The model may finish earlier.

If memory usage is too high, reduce the generation limit and the amount of retrieved context. The answer prompt and model end-of-sequence behavior also affect the actual response length.

### Conversation memory

Conversations are saved to:

```text
.rag_round_memory/<session_id>/memory.md
```

Override the directory with the `RAG_ROUND_MEMORY_DIR` environment variable.

Run only one server process per memory directory. Sessions are limited to 30 rounds, and oversized conversations must be continued in a new session.

Conversation memory is runtime data and is excluded from Git.

## 6. Start the Vue Frontend — Optional

Keep the backend running and open another terminal.

From this repository's root:

```bash
cd nlp/legal-portal
npm ci
npm run dev
```

Open:

**http://127.0.0.1:5173/**

The bundled Vite configuration proxies `/api/*` requests to:

```text
http://127.0.0.1:6008
```

Both services must remain running:

- Vue/Vite serves the frontend.
- Python handles model inference and retrieval.

If the frontend and backend run on different machines, change the `target` values under both `server.proxy` and `preview.proxy` in `vite.config.ts` to the reachable backend address.

### Latest standalone frontend

The latest bilingual chat interface is maintained separately:

https://github.com/EarthWindandFire1/legal-portal

Follow that repository's deployment instructions when using it.

The `nlp/legal-portal/` directory in this repository preserves the frontend version from the local backend project. It does not automatically synchronize with the standalone frontend repository.

### GitHub Pages and CORS

GitHub Pages hosts static frontend files. It does not run the Python backend or the Vite development proxy.

The hosted frontend must connect directly to a valid HTTPS backend endpoint.

The root-level `rag_round.py` includes CORS support for:

```text
https://earthwindandfire1.github.io
```

It handles `OPTIONS` preflight requests and adds the appropriate origin header to backend responses.

If you change the frontend domain, update `ALLOWED_ORIGINS` in `rag_round.py` and restart the backend. An origin contains only the scheme, hostname, and optional port; do not include a URL path or trailing slash.

If the cloud platform changes the backend's public URL, update the standalone frontend's API configuration and rebuild its deployment.

## 7. Verify the Installation

### Offline checks

These tests do not download models or require a GPU:

```bash
python -m unittest test_rag_round -v
python -m py_compile rag_round.py rag_backend.py
```

The offline tests use mocked model behavior. Passing them does not replace an actual GPU inference test.

### Submit a question

After the backend has finished starting, run the following in a Linux terminal:

```bash
curl -X POST http://127.0.0.1:6008/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"公司拖欠两个月工资，我应该怎么办？","session_id":null}'
```

The example asks how to handle two months of unpaid wages.

For follow-up questions, include the `session_id` returned by the previous response.

### Restore a session

Replace `YOUR_SESSION_ID` with an actual session ID:

```bash
curl 'http://127.0.0.1:6008/history?session_id=YOUR_SESSION_ID'
```

### Check CORS preflight handling

This local check verifies the backend's CORS handler:

```bash
curl -i -X OPTIONS http://127.0.0.1:6008/ask \
  -H 'Origin: https://earthwindandfire1.github.io' \
  -H 'Access-Control-Request-Method: POST' \
  -H 'Access-Control-Request-Headers: content-type'
```

Expected status:

```text
204 No Content
```

Expected response headers include:

```text
Access-Control-Allow-Origin: https://earthwindandfire1.github.io
Access-Control-Allow-Methods: GET, POST, OPTIONS
Access-Control-Allow-Headers: Content-Type, Accept
```

To verify the complete public deployment, repeat the request using your cloud backend's HTTPS URL instead of the local address.

## 8. Troubleshooting

| Problem | What to check |
| --- | --- |
| Model or tokenizer files cannot be found | Confirm the directory structure, download completion, and startup paths |
| FAISS or pickle loading fails | Run `git lfs pull` and confirm that the index files are not LFS text pointers |
| `torch.cuda.is_available()` returns `False` | Check the NVIDIA driver, GPU visibility, and whether PyTorch is CUDA-enabled |
| CUDA runs out of memory | Use a GPU with at least 32 GB VRAM, close other GPU workloads, reduce generation/context limits, and keep retrieval on the CPU |
| Local frontend works but GitHub Pages requests fail | Check the public HTTPS backend URL, CORS response headers, and whether `OPTIONS` returns `204` |
| Session does not exist or has reached its limit | Start a new session or check the configured memory directory |
| Backend still behaves like the old version | Stop the old process and restart the intended root-level entry point |
| Vue cannot connect to the backend | Confirm Python is running and that the Vite proxy target points to it |
| Standalone intent service reports a ModelScope tokenizer path error | Its legacy loader contains a fixed path; change it to your local tokenizer directory |

The standalone loaders in `intent_eval.py` and `intent_eval_backend.py` contain a legacy tokenizer path:

```text
/root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B
```

This affects those scripts when used independently. The recommended root-level multi-turn entry point loads the intent model through the shared pipeline and does not require starting the legacy standalone service.

Use `rag_backend.py` for single-turn operation and `rag_round.py` for multi-turn conversations and the CORS configuration described above.

## 9. Repository Contents and Validation Scope

The repository includes:

- Backend source code.
- The bundled Vue frontend source.
- Offline flow tests.
- Retrieval indexes through Git LFS.
- Project presentation files.
- Setup and deployment documentation.

Model weights are provided separately through Hugging Face. Dependency directories, build caches, temporary presentation files, and conversation memory are excluded from Git.

The local project synchronization was checked with:

- 11 offline flow tests.
- Python syntax compilation.
- CORS preflight and error-response header checks.
- The bundled Vue frontend production build.
- Git LFS integrity checks.

These checks did not include a full GPU inference run.

## Experimental Results

The following tables preserve the project's recorded experimental results. They are not results from the installation checks above.

### Intent Classification

**Table 1. Results on the Inference400 Dataset**

| Class / Average | Qwen3:0.6b Precision | Qwen3:0.6b Recall | Qwen3:0.6b F1-score | Qwen3:1.7b Precision | Qwen3:1.7b Recall | Qwen3:1.7b F1-score | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legal | 74.91 | **100.00** | 85.65 | 95.24 | **100.00** | **97.56** | 200 |
| Policy-violating | **100.00** | 33.00 | 49.62 | **100.00** | 94.00 | 96.91 | 100 |
| Chitchat | 95.00 | 95.00 | **95.00** | **100.00** | 95.00 | **97.44** | 100 |
| Micro average | 82.00 | 82.00 | 82.00 | 97.49 | 97.25 | 97.37 | 400 |
| Macro average | 89.97 | 76.00 | 76.76 | 98.41 | 96.33 | 97.30 | 400 |
| Weighted average | 86.20 | 82.00 | 78.98 | 97.62 | 97.25 | 97.37 | 400 |

**Table 2. Results on the Intent_part2000 Dataset**

| Class / Average | Qwen3:0.6b Precision | Qwen3:0.6b Recall | Qwen3:0.6b F1-score | Qwen3:1.7b Precision | Qwen3:1.7b Recall | Qwen3:1.7b F1-score | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legal | 73.42 | **100.00** | 84.67 | 90.74 | **100.00** | 95.15 | 1000 |
| Policy-violating | **100.00** | 26.80 | 42.27 | **100.00** | 84.00 | 91.30 | 500 |
| Chitchat | 98.02 | 98.80 | **98.41** | 99.15 | 93.80 | **96.40** | 500 |
| Micro average | 81.40 | 81.40 | 81.40 | 94.69 | 94.45 | 94.57 | 2000 |
| Macro average | 90.48 | 75.20 | 75.12 | 96.63 | 92.60 | 94.28 | 2000 |
| Weighted average | 86.21 | 81.40 | 77.51 | 94.93 | 94.45 | 94.50 | 2000 |

### Baseline Answer Evaluation

**Table 3. 0/1 Evaluation on the Qa_testset_500 Dataset**

Judge model: Qwen3:32b.

| Metric | Qwen3:0.6b | Qwen3:1.7b | Support |
| --- | ---: | ---: | ---: |
| Consistency | **71.40** | **80.40** | 500 |

### Retrieval and Reranking Evaluation

**Table 4. Retrieval Evaluation on the Qa_testset_100 Dataset**

Judge model: Qwen3:32b.

| Metric | BGE-large | BM25 | Union | Weighted Fusion | RRF |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recall | **59.81** | **46.62** | **69.87** | **68.87** | **66.62** |

**Table 5. Reranking Evaluation on the Qa_testset_100 Dataset**

Judge model: Qwen3:8b.

| Metric | RRF + BGE-base | RRF + BGE-large |
| --- | ---: | ---: |
| Recall | **55.87** | **61.53** |

### Query Rewriting and RAG Answer Evaluation

**Table 6. 0/1 Evaluation on the Qa_testset_500 Dataset**

Judge model: Qwen3:32b.

| Model | Baseline | RAG | Rewrite + RAG |
| --- | ---: | ---: | ---: |
| Qwen3:4b | 86.00 | 89.60 | 87.80 |
| Qwen3:8b | **89.60** | **91.80** | **92.40** |

### Supervised Fine-Tuning (SFT) Evaluation

**Table 7. Qwen3:8b SFT 0/1 Evaluation on the Qa_val_500 Dataset**

Judge model: Qwen3:32b.

| Experiment | Consistency | Win Rate | Epochs | Rank |
| --- | ---: | ---: | ---: | ---: |
| 1 | 89.00 | 65.24 | 0.5 | 8 |
| 2 | 90.40 | 66.87 | 0.5 | 16 |
| 3 | 87.20 | 65.30 | 1 | 8 |
| 4 | 88.60 | 65.86 | 1 | 16 |
| 5 | 87.98 | 67.06 | 2 | 8 |
| 6 | 90.20 | 65.86 | 2 | 16 |
| 7 | **91.80** | 67.06 | 3 | 8 |
| 8 | 91.18 | **68.69** | 3 | 16 |

### Direct Preference Optimization (DPO) Evaluation

**Table 8. Qwen3:8b DPO 0/1 Evaluation on the Qa_val_500 Dataset**

Judge model: Qwen3:32b.

| Experiment | Consistency | Win Rate | Epochs | Rank |
| --- | ---: | ---: | ---: | ---: |
| 1 | 92.00 | 87.07 | 0.5 | 8 |
| 2 | **95.00** | 87.27 | 0.5 | 16 |
| 3 | 94.40 | 85.25 | 1 | 8 |
| 4 | 92.60 | 87.27 | 1 | 16 |
| 5 | **95.00** | 87.68 | 2 | 8 |
| 6 | **95.00** | **88.87** | 2 | 16 |
| 7 | 93.40 | 86.87 | 3 | 8 |
| 8 | 94.40 | 87.88 | 3 | 16 |
