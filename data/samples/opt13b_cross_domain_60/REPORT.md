# OPT-1.3B MorphMark 跨领域配对生成

已保存 **60/60 组、120/120 篇**，其中 120 篇经过独立 CPU 校验。

## 运行配置

- 模型 `facebook/opt-1.3b`，revision `3f5c25d0bc631cb57ac65913f76e22c2dfb61d62`。分词器 `GPT2TokenizerFast`，使用同一 revision，Transformers 4.57.6，Tokenizers 0.22.2。
- MorphMark-exp，MarkLLM `0a4fe8c642b31b8a8c4993615b1c70a0c300d918`。沿用 pilot 参数，评分规则 `z > 2.0`。每组水印和对照共用 Prompt 与 seed。
- NVIDIA GeForce RTX 4060 Laptop GPU，驱动 621.24，GPU PyTorch 2.11.0+cu128，CUDA runtime 12.8，独立 CPU PyTorch 2.14.1+cpu。
- FP16，batch size 1，`do_sample=true`，`temperature=0.8`，`top_p=0.95`，`top_k=0`，`min_new_tokens=216`，`max_new_tokens=216`。
- Prompt 分词含 BOS。续写解码时关闭空格清理。CPU 检测只读取续写，分词时关闭特殊 Token 添加。

## 检测结果

| 范围 | 完整配对 | 水印篇数 | 无水印篇数 | 水印检出 | 无水印未检出 | 水印 z 均值 / 最小 / 最大 | 无水印 z 均值 / 最小 / 最大 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部 | 60 | 60 | 60 | 60/60（100.00%） | 58/60（96.67%） | 7.7897 / 3.7510 / 10.1617 | -0.4706 / -3.2054 / 2.6598 |
| science_technology | 10 | 10 | 10 | 10/10（100.00%） | 10/10（100.00%） | 7.7338 / 6.0697 / 10.1617 | -0.3274 / -2.2506 / 1.8414 |
| nature_environment | 10 | 10 | 10 | 10/10（100.00%） | 10/10（100.00%） | 7.9657 / 6.6153 / 9.7525 | -0.2864 / -1.4322 / 0.7502 |
| society_economy | 10 | 10 | 10 | 10/10（100.00%） | 9/10（90.00%） | 7.3110 / 5.3878 / 9.0705 | -0.2799 / -2.2506 / 2.6598 |
| history_culture | 10 | 10 | 10 | 10/10（100.00%） | 10/10（100.00%） | 8.1294 / 5.3878 / 9.3433 | -0.6274 / -2.2506 / 1.2958 |
| daily_life | 10 | 10 | 10 | 10/10（100.00%） | 10/10（100.00%） | 8.1374 / 5.0585 / 9.8889 | -0.2660 / -1.5686 / 1.4322 |
| story_narrative | 10 | 10 | 10 | 10/10（100.00%） | 9/10（90.00%） | 7.4610 / 3.7510 / 9.4797 | -1.0366 / -3.2054 / 2.3870 |

- 水印漏检（有分数） 无。
- 无水印误报（有分数） SE10-control、SN04-control。
- 缺失 0 篇，ID 无。
- 未得到检测分数 0 篇，ID 无。

## Token 与一致性

- 实际生成长度为 216 Token × 120 篇。
- CPU 评分长度为 214 Token × 3 篇，215 Token × 117 篇。
- 精确重新分词 116/120 篇（96.67%）。两套环境对同一续写正文计算出的 Token ID 逐篇一致，经比较后单独记录是否等于原始生成 ID。
- 首三条 Prompt 的生成前绿表核验 93/93 位置匹配。原生 CUDA 排列与 CPU 在这批上下文中有 93 处不同。
- 独立 CPU 对应复算了水印生成时的 12960/12960 个绿表位置。
- 提前 EOS 0 篇，ID 无。
- 异常 Token 0 篇，ID 无。
- Unicode 替代字符 2 篇，ID SE03-control、SE07-control。
- 重新分词偏差 4 篇，ID SE03-control、SE07-control、DL03-control、DL07-wm。

### 技术异常处理

保留原始生成 ID 与逐篇结果，按解码后的正文评分，记录实际长度及偏差。
- `SE03-control`  unicode_replacement_character, retokenization_differs_from_raw_ids。原始 216 Token，重新分词 215 Token，CPU 评分 214 Token，Unicode 替代字符 1 个。
- `SE07-control`  unicode_replacement_character, retokenization_differs_from_raw_ids。原始 216 Token，重新分词 216 Token，CPU 评分 215 Token，Unicode 替代字符 1 个。
- `DL03-control`  retokenization_differs_from_raw_ids。原始 216 Token，重新分词 215 Token，CPU 评分 214 Token，Unicode 替代字符 0 个。
- `DL07-wm`  retokenization_differs_from_raw_ids。原始 216 Token，重新分词 215 Token，CPU 评分 214 Token，Unicode 替代字符 0 个。

## 运行开销

- 累计生成 855.95 秒。已结束运行段在绿表预检、模型加载、推理、保存和 CPU 核验上共耗时 891.05 秒。
- 水印篇均 7.62 秒，无水印篇均 6.65 秒。
- 推理时 PyTorch 峰值已分配 2567.67 MiB，峰值保留 2796.00 MiB。
- 输出目录新增文件共 2,077,781 字节（1.98 MiB）。

## 实验输入

- [samples.jsonl](samples.jsonl) 保存配对正文、真实嵌入状态、检测结果、原始 Token ID 及绿表审计。
- [run.json](run.json) 保存运行配置、逐篇记录索引和统计，可用 `sample_id` 回查原样本。
