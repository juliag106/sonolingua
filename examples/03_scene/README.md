# 示例 03：零样本场景标注

不需要训练分类头，直接把候选场景当作文本提示，与音频嵌入比相似度。

```bash
python examples/03_scene/run.py
```

想换成自己的场景集合：

```python
from sonolingua.tasks.scene import ZeroShotSceneTagger
tagger = ZeroShotSceneTagger(model.text_encoder, labels=["rain", "traffic", "birdsong"])
```
