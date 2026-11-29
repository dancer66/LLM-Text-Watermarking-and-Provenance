# MorphMark 跨领域英文 Prompt 集

这 60 条英文续写前缀用于正式配对生成。每条前缀对应一篇 MorphMark-exp 水印续写和一篇同模型无水印续写，已归档的 120 篇正文位于 `data/samples/opt13b_cross_domain_60/`。

来源统一为 `custom_curated`，即本项目为课程重新编写的段落开头。`reportage` 表示新闻或纪实笔法，场景是为实验编写的。数据集不取自 C4，五个 pilot Prompt 单独保存在 `data/samples/opt13b_pilot/samples.jsonl`。

| 领域 | ID | 数量 | 子话题示例 |
|---|---|---:|---|
| `science_technology` | ST01–ST10 | 10 | 语音识别、光纤、桥梁、储能、实验对照 |
| `nature_environment` | NE01–NE10 | 10 | 沙丘、河狸池塘、积雪、泥炭地、珊瑚 |
| `society_economy` | SE01–SE10 | 10 | 公交、租赁、职业培训、托育、社区报纸 |
| `history_culture` | HC01–HC10 | 10 | 壁画修复、民歌、木筹记账、考古、印刷 |
| `daily_life` | DL01–DL10 | 10 | 渡轮旅行、攀岩、面包储存、缝补、合租 |
| `story_narrative` | SN01–SN10 | 10 | 明信片、旧影院、访客、食谱、拍卖会 |

## 文件、Token 与种子

- `prompts.jsonl` 是生成输入和维护源，UTF-8 编码，每行一个对象。字段依次为 `prompt_id`、`domain`、`subtopic`、`style`、`prompt`、`prompt_token_count`、`source`、`seed`。
- `prompts.csv` 从 JSONL 导出，字段顺序和原文一致，带 UTF-8 BOM 以便 Excel 识别编码。
- `prompt_token_count` 用 pilot 相同的本地 `GPT2TokenizerFast` 计算，模型为 `facebook/opt-1.3b`，固定 revision `3f5c25d0bc631cb57ac65913f76e22c2dfb61d62`，Transformers 4.57.6。调用 `tokenizer.encode(prompt, add_special_tokens=True)`，使用完整字符串，不截断，计入一个 BOS。实测最小 29、最大 33、平均 31.53 Token。
- 种子按上表领域顺序和 ID 编号递增。第 1 条为 `2026112506`，第 60 条为 `2026112565`，接在 pilot 的 `2026112501`–`2026112505` 之后。同一 ID 的两种生成重设为相同种子。调整文件顺序时保留每条 ID 和种子的绑定。

## 检查与更新

在 `MorphMark-Demo` 根目录运行以下命令。先按仓库根目录 README 准备 OPT 分词器。验证器只从固定 revision 的本地缓存读取分词器。

```powershell
.\.venv\Scripts\python.exe -B data\prompts\cross_domain_60\validate_prompts.py
```

修改时在 JSONL 编辑对应行的 `prompt`，保留字段及 ID、领域、种子。CSV 中的修改可先复制回 JSONL。然后重新计算 Token 数、导出 CSV 并验证两份文件。

```powershell
.\.venv\Scripts\python.exe -B data\prompts\cross_domain_60\validate_prompts.py --refresh
.\.venv\Scripts\python.exe -B data\prompts\cross_domain_60\validate_prompts.py
```

验证器检查数量、领域、ID、来源、25–35 Token 范围、实际计数、种子、重复和 CSV 一致性。英文格式检查使用启发式规则，语言自然度和话题多样性另行通读。相似度比较采用规范化词序列相似度和词二元组 Jaccard，分别以 0.65 和 0.30 为提示阈值。实测内部 1,770 对和与五个 pilot 的 300 对均未触发提示。

## 批量生成入口

正式批量生成读取 `prompts.jsonl`，以 Prompt ID 和 seed 配对，并保留领域、子话题、文体和来源。生成环境和独立输出目录的用法见[仓库根目录](../../../README.md#可选的-gpu-生成环境)。
