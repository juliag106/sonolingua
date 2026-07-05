# SonoLingua

[![CI](https://github.com/juliag106/sonolingua/actions/workflows/ci.yml/badge.svg)](https://github.com/juliag106/sonolingua/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**统一声学编码器 × 大语言模型**——用一套接口完成声学场景理解、音频-文本检索与描述生成。

SonoLingua 把「声学前端 → 声学编码器 → 模态桥接 → 语言模型」这条链路封装成一个对象。
核心实现只依赖 NumPy，装好就能离线跑；需要更强表征时，再按需接入 `torch` / `transformers` 后端。

## 为什么做这个

音频描述、声学检索、场景标注这些任务，往往各自有一套代码、一套数据格式、一套评测脚本。
SonoLingua 想说明的观点是：**它们可以共享同一个声学嵌入空间**——
只要把声学编码器的输出投影到文本 / 语言模型的空间里，检索、分类、生成就都变成了这个空间上的操作。

## 安装

```bash
pip install sonolingua              # 仅核心（NumPy）
pip install "sonolingua[llm]"       # 需要 transformers 语言模型后端时
```

从源码：

```bash
git clone https://github.com/juliag106/sonolingua.git
cd sonolingua
pip install -e ".[dev]"
```

## 快速上手

```python
import numpy as np
from sonolingua import SonoLingua

model = SonoLingua()
signal = np.random.default_rng(0).standard_normal(16000)  # 用你自己的波形替换

# 1) 描述生成
print(model.caption(signal))

# 2) 零样本场景理解
for score in model.tag_scene(signal, top_n=3):
    print(f"{score.probability:.2f}  {score.label}")

# 3) 音频-文本检索
retriever = model.build_retriever([signal], keys=["clip_0"])
hits = model.retrieve_by_text("a dog barking", retriever, k=1)
print(hits[0].key, hits[0].score)
```

命令行：

```bash
sonolingua info
sonolingua caption path/to/clip.wav
sonolingua scene   path/to/clip.wav --top-n 3
```

## 架构一览

```
波形 ──▶ 对数梅尔前端 ──▶ 声学编码器 ──▶ 模态投影 ──▶ 软提示适配器 ──▶ 语言模型
                          │                                            │
                          └──────────── 共享嵌入空间 ◀── 文本编码器 ────┘
                                        （检索 / 场景标注）
```

各模块都遵循稳定的接口，可单独替换：编码器实现 `AcousticEncoder`，语言模型实现 `LanguageModel` 协议。

## 主要能力

- **对数梅尔前端**：纯 NumPy 的 STFT + 梅尔滤波器组
- **可插拔声学编码器**：内置轻量卷积参考实现，通过注册表切换
- **模态桥接**：线性投影（支持闭式最小二乘标定）+ 软提示适配器
- **三大任务**：检索、零样本场景标注、描述生成
- **评测**：检索（Recall@K / mRR / mAP）与描述（BLEU / ROUGE-L / CIDEr 风格）指标

## 文档

- [架构设计](docs/architecture.md)
- [使用指南](docs/usage.md)
- [设计笔记](docs/design-notes.md)
- [API 参考](docs/api-reference.md)

## 路线图

当前版本用离线参考后端跑通了完整链路。后续计划：

- [ ] 接入真实预训练声学编码器（PANN / BEATs / HTSAT）作为可选后端
- [ ] 用 sentence-transformer 替换哈希词袋文本编码器
- [ ] 提供 `transformers` 语言模型后端的开箱即用封装
- [ ] 增加 AudioCaps / Clotho manifest 的下载与加载脚本
- [ ] 对齐官方 `aac-metrics`，补充 SPICE / FENSE 等指标

欢迎在 issue 里讨论优先级。

## 许可

[MIT](LICENSE)
