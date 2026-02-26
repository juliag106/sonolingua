# 架构设计

SonoLingua 的核心是一条单向数据流，外加一个把音频与文本对齐的共享嵌入空间。

## 数据流

```
波形 signal: np.ndarray[float]  (mono, sample_rate)
   │
   ▼  features/  —— 对数梅尔前端
log-mel: [n_frames, n_mels]
   │
   ▼  encoders/  —— 声学编码器（AcousticEncoder）
audio_emb: [embed_dim]        （L2 归一化）
   │
   ├───────────────▶  tasks/retrieval  —— 与文本嵌入做余弦检索
   ├───────────────▶  tasks/scene      —— 与场景原型做零样本分类
   │
   ▼  bridge/  —— 线性投影 + 软提示适配器
prefix: [n_tokens, embed_dim]
   │
   ▼  llm/  —— 语言模型（LanguageModel 协议）
caption: str
```

## 模块职责

| 包 | 职责 | 关键类型 |
|----|------|----------|
| `features/` | STFT、梅尔滤波器组、对数梅尔谱 | `log_mel_spectrogram` |
| `encoders/` | 帧序列 → 定长片段嵌入；注册表 | `AcousticEncoder`、`ConvEncoder` |
| `text/` | 分词 + 哈希词袋文本编码器 | `HashingTextEncoder` |
| `bridge/` | 声学嵌入 → 语言模型空间 | `LinearProjector`、`SoftPromptAdapter` |
| `llm/` | 语言模型协议、解码、模板、离线 mock | `LanguageModel`、`MockLanguageModel` |
| `tasks/` | 检索、场景标注、描述生成 | `AudioTextRetriever`、`ZeroShotSceneTagger`、`CaptionGenerator` |
| `metrics/` | 检索与描述评测指标 | `recall_at_k`、`bleu`、`cider` |
| `data/` | wav 读写、jsonl manifest、标签体系 | `Manifest`、`read_wav` |
| `pipeline.py` | 把上述部件组装为门面对象 | `SonoLingua` |

## 共享嵌入空间

声学编码器与文本编码器都输出 `embed_dim` 维、L2 归一化的向量。
因此：

- **检索**：文本查询嵌入 vs 音频嵌入库，取余弦 Top-K。
- **场景标注**：每个候选标签展开成若干自然语言提示，编码后取平均得到「原型」，音频嵌入对原型打分并 softmax。
- **描述生成**：音频嵌入经桥接进入语言模型空间，作为软提示前缀驱动生成。

这种「一个空间、多种任务」的设计，来自对比式音频-语言预训练（CLAP 一类）与 LLaVA 式模态连接器的共同思路。

## 可替换点

- 换编码器：实现 `AcousticEncoder` 并 `register("name", Factory)`，即可在配置里用 `encoder.name` 选中。
- 换语言模型：任何满足 `LanguageModel.generate(prompt, prefix, config)` 的对象都能传入 `SonoLingua(language_model=...)`。
- 换文本表征：目前是哈希词袋，可替换为 sentence-transformer，只要维度对齐。
