# Changelog

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)，格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。

## [0.3.0] - 2026-07

### 新增
- README 增加路线图（Roadmap），说明接入真实预训练编码器与 LLM 后端的计划。
- 安全策略 `SECURITY.md` 与行为准则 `CODE_OF_CONDUCT.md`，完善社区治理文档。

### 变更
- 文档整体校订，统一术语与示例输出。

## [0.2.0] - 2026-07

### 新增
- 配置预设 `SonoLinguaConfig.preset("speech" | "hifi")` 与 `from_yaml` / `from_dict` 加载。
- 检索基准脚本 `benchmarks/retrieval_benchmark.py`。
- 发布与 CodeQL 安全扫描工作流。

### 修复
- 修正 `.coveragerc` 的 INI 语法，覆盖率统计现在能正常读取配置。

## [0.1.0] - 2026-07

首个公开版本。

### 新增
- 对数梅尔前端：纯 NumPy 的 STFT、梅尔滤波器组与对数梅尔谱。
- 可插拔声学编码器：`AcousticEncoder` 抽象基类、注册表、轻量卷积参考实现 `ConvEncoder`。
- 文本侧：分词器与哈希词袋文本编码器 `HashingTextEncoder`。
- 模态桥接：线性投影 `LinearProjector`（含闭式标定）与软提示适配器 `SoftPromptAdapter`。
- 语言模型：`LanguageModel` 协议、解码工具、提示模板、离线 `MockLanguageModel`。
- 三大任务：`AudioTextRetriever`、`ZeroShotSceneTagger`、`CaptionGenerator`。
- 评测指标：检索（Recall@K / mRR / mAP）与描述（BLEU / ROUGE-L / CIDEr 风格）。
- 数据：WAV 读写、jsonl manifest、场景标签体系。
- 门面对象 `SonoLingua` 与命令行 `sonolingua`。

[0.3.0]: https://github.com/juliag106/sonolingua/releases/tag/v0.3.0
[0.2.0]: https://github.com/juliag106/sonolingua/releases/tag/v0.2.0
[0.1.0]: https://github.com/juliag106/sonolingua/releases/tag/v0.1.0
