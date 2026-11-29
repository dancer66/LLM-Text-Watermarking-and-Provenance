# MorphMark 文本水印复现与演示

本项目复现 [MorphMark（ACL 2025）](https://aclanthology.org/2025.acl-long.240/) 的 MorphMark-exp 配置，在 OPT-1.3B 生成时根据绿表概率质量自适应调整采样分布。GPU 生成复用 MarkLLM 的嵌入逻辑，使用 CPU 计算绿表索引以匹配独立的 CPU 检测器。检测阈值为 `z > 2.0`，检测对象是该配置下的 MorphMark 信号。

Gradio 演示包含三个页面：

- **水印检测与攻击**：加载六个领域的成对样本或输入文本，查看 z-score、Δz、Token 着色及文本差异。施加攻击后手动点击「检测水印」，再按需保存实验。
- **MorphMark 原理**：通过五个步骤演示绿表选择、自适应强度和概率重分配。
- **攻击实验统计**：浏览正式批量实验的原始记录、四张图和筛选结果。手动实验单独写入本地文件。

七种攻击为 Unicode 同形字符替换、相邻字符交换、字符删除、Word-S 随机 WordNet 同义词替换、Word-D 单词删除、文本截断和文本混合。

## Windows CPU 快速启动

在 64 位 Windows 上按以下 PowerShell 命令操作，使用 Python 3.10。准备阶段需要联网下载 Python 依赖、OPT 分词器和 WordNet；准备完成后可本地运行演示，CPU 端无需模型权重。

```powershell
git clone https://github.com/dancer66/LLM-Text-Watermarking-and-Provenance.git
cd LLM-Text-Watermarking-and-Provenance
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.prepare_opt
.\.venv\Scripts\python.exe -m nltk.downloader -d .\.venv\share\nltk_data wordnet
.\.venv\Scripts\python.exe app.py
```

在浏览器打开 [本地演示](http://127.0.0.1:7860)。WordNet 用于 Word-S。其余演示功能可在未安装该语料时使用。

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m core.detector
.\.venv\Scripts\python.exe data/prompts/cross_domain_60/validate_prompts.py
```

## 项目结构

| 路径 | 内容 |
| --- | --- |
| `app.py`、`assets/lab.css` | Gradio 入口和样式 |
| `core/` | CPU 检测、Token 着色、GPU 绿表适配、七种攻击及统计 |
| `scripts/` | 分词器准备、OPT 配对生成、CPU 批量评测 |
| `third_party/MarkLLM/` | 固定上游版本的 MorphMark 实现、配置、许可证与校验清单 |
| `data/prompts/cross_domain_60/` | 60 条自编英文 Prompt、固定种子和验证脚本 |
| `data/samples/opt13b_cross_domain_60/` | 60 组、120 篇正式配对样本及生成记录 |
| `data/samples/opt13b_pilot/` | 独立的 5 组试运行样本 |
| `data/experiments/batch_cross_domain_60/` | 逐次攻击 JSONL、配置、汇总及 CSV/PNG 导出 |

## 实验结果

| 指标 | 归档结果 |
| --- | ---: |
| 水印续写检出 | 60/60 |
| 无水印对照正确未检出 | 58/60 |
| 有效攻击试验 | 1,260/1,260 |
| 使水印未检出的有效试验 | 43/1,260（3.41%） |
| 最高档 Word-D，删除 50% 单词 | 18/60（30.00%） |
| 最高档 Unicode 同形字符替换 | 11/60（18.33%） |

七种攻击各三档，每档使用 60 篇真实嵌入的续写。正式评测要求攻击产生实际修改且攻击后至少 50 个评分 Token，有效试验中 `z ≤ 2.0` 记为成功。各档位的编辑量和文本可用性不同，ASR 适用于本批次配置。见[正式样本摘要](data/samples/opt13b_cross_domain_60/REPORT.md)及[逐档攻击统计](data/experiments/batch_cross_domain_60/REPORT.md)。本地重新评测时请选择独立输出目录，例如：

```powershell
.\.venv\Scripts\python.exe -m scripts.run_batch_attacks --output _tmp_gen/batch-reproduction
```

## 可选的 GPU 生成环境

生成使用独立的 `.venv-gen`。已验证的组合为 64 位 Windows、Python 3.12、支持 CUDA 12.8 的 NVIDIA 驱动、RTX 4060 Laptop GPU。配对生成脚本使用 Windows 文件锁，并通过上面的 `.venv` 子进程复检。

```powershell
py -3.12 -m venv .venv-gen
.\.venv-gen\Scripts\python.exe -m pip install --upgrade pip
.\.venv-gen\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
.\.venv-gen\Scripts\python.exe -m pip install transformers==4.57.6 tokenizers==0.22.2 huggingface-hub==0.36.2 accelerate==1.16.0 numpy==2.4.4
.\.venv-gen\Scripts\python.exe -m scripts.prepare_opt --weights
.\.venv-gen\Scripts\python.exe -m scripts.opt13b_batch --prompts data/prompts/cross_domain_60/prompts.jsonl --output _tmp_gen/generated-pairs --limit 3
```

从同一输出目录继续生成时使用 `--resume`；将 `--limit 3` 改为 `--limit 60` 可完成整批。脚本固定 [OPT-1.3B revision](https://huggingface.co/facebook/opt-1.3b/tree/3f5c25d0bc631cb57ac65913f76e22c2dfb61d62)，每篇生成 216 个新 Token，FP16、batch size 1。可选权重约 2.63 GB，缓存在 `_model_cache/`，其使用条款见 [OPT-1.3B 模型卡](https://huggingface.co/facebook/opt-1.3b)。

## 来源与许可

仓库自有代码沿用根目录 [MIT License](LICENSE)。MarkLLM 的 MorphMark 源码来自固定提交 `0a4fe8c642b31b8a8c4993615b1c70a0c300d918`，保留原始声明和 Apache 2.0 许可。参见 [MarkLLM 来源说明](third_party/MarkLLM/SOURCE.md)。
