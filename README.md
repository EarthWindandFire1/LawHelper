# LawHelper — 法律咨询与多轮案件研判

基于 Qwen3 的法律问答项目，包含意图分类、问题改写、FAISS + BM25 混合检索、
BGE 相关性重排、SFT/DPO 适配器以及多轮会话记忆。前端支持逐轮补充案情、查看回答和参考资料。

**完整模型推理请准备至少 32GB 显存的 NVIDIA GPU。** 这是项目的部署要求；
长对话、较大的生成上限或把检索模型也放到 GPU 上会进一步增加显存需求。
只浏览前端或运行离线流程测试不需要 GPU。

- 后端源码：[EarthWindandFire1/LawHelper](https://github.com/EarthWindandFire1/LawHelper)
- 最新独立前端：[EarthWindandFire1/legal-portal](https://github.com/EarthWindandFire1/legal-portal)
- 在线前端：https://earthwindandfire1.github.io/legal-portal/
- 模型权重：[MichaeY/LawHelper-models](https://huggingface.co/MichaeY/LawHelper-models/tree/main)

## 1. 环境要求

推荐 Linux / Ubuntu、Python 3.10 或 3.11、可用的 NVIDIA 驱动和 CUDA 版 PyTorch。
建议至少 32GB 系统内存和 50GB 可用磁盘；模型约 26GiB，安装依赖、缓存和索引还需要额外空间。
使用 Vue 前端时另需 Node.js 22.12+ 和 npm；只使用后端自带网页不需要 Node.js。

以下命令以 Linux、Python 3.11 为例。需要先安装 Git、Git LFS，以及 Python 的 venv 支持。

## 2. 下载代码与检索索引

```bash
git lfs install
git clone https://github.com/EarthWindandFire1/LawHelper.git
cd LawHelper
git lfs pull
git lfs fsck
```

`rag/` 下的三个索引通过 Git LFS 提供。不要只下载 GitHub 的源码 ZIP 后直接启动，
也不要把 LFS 的文本指针文件当作真实索引。若拉取失败，先处理 Git LFS 的网络或配额问题。

## 3. 安装 Python 依赖

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '未检测到 GPU')"
```

上面的 PyTorch 命令使用 CUDA 12.4 wheel，要求服务器驱动兼容。
如果云端镜像已提供可用的 CUDA 版 PyTorch，可以保留该环境并安装 `requirements.txt`；
其他 CUDA 配置请使用 [PyTorch 官方安装命令](https://pytorch.org/get-started/locally/)。
`requirements.txt` 是依赖范围清单，并非已在所有 GPU 环境验证的锁定环境。

Windows 使用 `py -3.11 -m venv .venv` 创建环境，在 PowerShell 中运行
`.\.venv\Scripts\Activate.ps1` 激活；其他命令在项目根目录执行。
完整推理优先使用 Linux GPU 服务器。

## 4. 下载模型

在项目根目录执行：

```bash
hf download MichaeY/LawHelper-models --repo-type model --local-dir ./models
```

如果模型仓库需要授权，先运行 `hf auth login`。模型通过 Hugging Face 分发，
不重复提交到 GitHub；克隆代码后仍需要完成这一步。

目录应为：

```text
LawHelper/
├── rag_round.py                 # 推荐启动入口：多轮对话 + CORS
├── rag_backend.py               # 模型、检索、HTTP 公共实现；也可独立单轮运行
├── intent_eval.py               # 被后端导入的意图分类与改写函数
├── rag_frontend.html            # 后端自带网页，多轮入口会替换其脚本
├── requirements.txt
├── test_rag_round.py
├── models/
│   ├── qwen3-8b/
│   ├── qwen3-0.6b/
│   ├── bge-large-zh-v1.5/
│   ├── bge-reranker-large/
│   ├── sft_lora/checkpoint-18000/
│   └── dpo_lora/checkpoint-150/
├── rag/
│   ├── bm25_index.pkl
│   ├── faiss_chunks.pkl
│   └── faiss_index.bin
├── nlp/
│   ├── legal-portal/            # 本项目中保留的 Vue 前端版本
│   └── ...                     # 同步保留的后端副本；启动请使用根目录入口
└── presentation/               # 项目演示文稿
```

不要多套一层 `models/models/`。`nlp/` 中的 Python 副本依赖相邻的资源，
不是独立启动目录；本说明统一使用根目录的 Python 文件。
检索索引包含 pickle 文件，仅加载可信项目来源的索引。

## 5. 启动多轮后端及自带网页

在已激活的环境、项目根目录执行：

```bash
python rag_round.py --host 127.0.0.1 --port 6008 --intent-tokenizer ./models/qwen3-0.6b --retrieval-device cpu --max-new-tokens 8192
```

首次启动需要加载模型和适配器。日志出现“多轮网页已启动”后，打开：

**http://127.0.0.1:6008/**

这是可以直接提问的自带网页，不需要再启动意图分类 HTTP 服务，也不要双击 HTML 文件打开。
根目录多轮入口自行加载意图模型，不会调用旧独立脚本中写死 ModelScope 路径的加载函数。

若部署在云端，改用 `--host 0.0.0.0`，把云平台的公网 HTTPS 入口映射到内部
`6008` 端口。浏览器中应使用云平台给出的公网地址，不是 `0.0.0.0`。
代码更新后要重启 Python 服务。

默认 `--mode sft_dpo` 会先加载并合并 SFT adapter，再加载 DPO adapter，
适用于 DPO 在合并后的 SFT 底模上训练的情况。如果自己的 DPO 是继续训练同一个
SFT adapter，应使用 `--mode dpo`，避免重复应用 SFT。

常用参数：

| 参数 | 用途 |
| --- | --- |
| `--base-model` | 回答底模目录，默认 `models/qwen3-8b` |
| `--intent-model` / `--intent-tokenizer` | 意图模型与 tokenizer 路径 |
| `--sft-lora` / `--dpo-lora` | 两个适配器的目录 |
| `--rag-dir` | 检索索引目录，默认 `rag/` |
| `--retrieval-device cpu` | 默认在 CPU 上执行检索模型，减少显存占用 |
| `--max-new-tokens 8192` | 最终回答最大生成 token 数，不是汉字数 |
| `--context-k` / `--context-chars` | 参考片段数及每段长度，默认 5 / 1800 |

当前代码未指定生成上限时默认值较大（40960），建议按上面的命令显式传入 8192；
显存紧张时进一步减小生成长度和参考上下文。回答实际长度也受提示词与模型结束标记影响。
`python rag_round.py --help` 可查看全部启动参数。

会话保存在 `.rag_round_memory/<session_id>/memory.md`，可通过
`RAG_ROUND_MEMORY_DIR` 环境变量修改目录。不要让多个服务进程同时写入同一记忆目录。
会话上限为 30 轮；对话过长时需要新建会话。

## 6. 启动 Vue 前端（可选）

保留后端终端运行，再开一个终端，从本仓库根目录执行：

```bash
cd nlp/legal-portal
npm ci
npm run dev
```

访问 **http://127.0.0.1:5173/**。此版本的 Vite 把 `/api/*` 请求代理到
`http://127.0.0.1:6008`。前后端需要同时运行，Vue 前端负责界面，Python 后端负责推理。
如果两者不在同一台电脑，在 `vite.config.ts` 中修改 `server.proxy` 和
`preview.proxy` 的 `target` 为可访问的后端地址。

最新的中英文聊天界面在独立的
[legal-portal 仓库](https://github.com/EarthWindandFire1/legal-portal)，可按其部署说明运行。
本仓库的 `nlp/legal-portal` 保留本地项目版本，不会随独立仓库自动同步。

GitHub Pages 只托管静态前端，不会启动 Python 服务或 Vite 代理。线上前端需要直连
有效的 HTTPS 后端地址。根目录 `rag_round.py` 已允许
`https://earthwindandfire1.github.io` 的跨域请求，并处理 `OPTIONS` 预检。
如果更换网站域名，应修改 `ALLOWED_ORIGINS` 后重启服务；来源不包含路径和末尾斜杠。
云平台的后端地址变化时，也需要更新独立前端的 API 地址并重新构建发布。

## 7. 检查运行结果与常见问题

无需 GPU 或模型的离线流程检查：

```bash
python -m unittest test_rag_round -v
python -m py_compile rag_round.py rag_backend.py
```

后端启动后，可在 Linux 终端发送请求：

```bash
curl -X POST http://127.0.0.1:6008/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"公司拖欠两个月工资，我应该怎么办？","session_id":null}'
```

后续提问携带返回的 `session_id`。`GET /history?session_id=...` 可恢复会话。
离线测试使用模拟模型，不能替代 GPU 实际推理验证。

| 现象 | 检查方式 |
| --- | --- |
| 找不到模型或 tokenizer | 检查目录结构、下载是否完整，以及启动参数是否指向本机路径 |
| FAISS / pickle 加载错误 | 执行 `git lfs pull`，确认索引不是 LFS 文本指针 |
| `CUDA: False` | 检查 NVIDIA 驱动、GPU 是否可见、PyTorch 是否为 CUDA 版本 |
| 显存不足 | 使用至少 32GB 显存 GPU，关闭其他 GPU 程序，降低生成长度，检索保留在 CPU |
| 本地正常、GitHub Pages 提交失败 | 检查后端公网 HTTPS 地址、CORS 响应头及 OPTIONS 是否返回 204 |
| 会话不存在或超过轮数 | 点击“新建会话”，或者检查服务使用的记忆目录 |
| 旧独立意图服务 tokenizer 路径错误 | `intent_eval_backend.py` 的独立加载器仍有 ModelScope 路径，需改成本机 tokenizer 目录；主多轮入口不需要启动它 |

`rag_backend.py` 是单轮入口；推荐使用 `rag_round.py` 获得多轮记忆与跨域支持。
历史实验脚本 `rag.py`、`intent_eval.py` 和实验结果保留在仓库中。


## Experimental Results

### Intent Classification

**Table 1. Results on the Inference400 Dataset**

| Class / Average | Qwen3:0.6b Precision | Qwen3:0.6b Recall | Qwen3:0.6b F1-score | Qwen3:1.7b Precision | Qwen3:1.7b Recall | Qwen3:1.7b F1-score | Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legal | 74.91 | **100.00** | 85.65 | 95.24 | **100.00** | **97.56** | 200 |
| Policy-violating | **100.00** | 33.00 | 49.62 | **100.00** | 94.00 | 96.91 | 100 |
| Chitchat | 95.00 | 95.00 | **95.00** | **100.00** | 95.00 | 97.44 | 100 |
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
| Weighted average | 86.21 | 81.40 | 77.51 | 95.14 | 94.45 | 94.50 | 2000 |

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
