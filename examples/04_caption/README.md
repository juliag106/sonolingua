# 示例 04：描述生成 + 评测

跑通「音频 → 桥接 → 语言模型 → 描述」整条链路，并用内置指标打分。

```bash
python examples/04_caption/run.py
```

> 内置 `MockLanguageModel` 只保证确定性与接口正确，描述本身没有语义质量。
> 换成 `transformers` 后端（`pip install "sonolingua[llm]"`）后才会产生真实描述。
