# 使用指南

## 加载音频

核心自带一个纯标准库的 16-bit PCM WAV 读写器：

```python
from sonolingua.data import read_wav, write_wav

signal, sr = read_wav("clip.wav")   # signal: float64, 单声道, 取值 [-1, 1]
write_wav("out.wav", signal, sr)
```

需要更多格式（flac/ogg/mp3）时，用 `soundfile`/`torchaudio` 自行解码成 NumPy 数组再喂给框架即可——
框架内部只认 `np.ndarray`。

## 特征前端

```python
from sonolingua.config import FeatureConfig
from sonolingua.features import log_mel_spectrogram

cfg = FeatureConfig(sample_rate=16000, n_fft=400, hop_length=160, n_mels=64)
mel = log_mel_spectrogram(signal, cfg)   # [n_frames, n_mels]
```

## 三大任务

```python
from sonolingua import SonoLingua

model = SonoLingua()

caption = model.caption(signal)                 # 描述生成
tags    = model.tag_scene(signal, top_n=3)      # 零样本场景标注
emb     = model.embed_audio(signal)             # 直接取音频嵌入
```

### 检索

```python
signals = [read_wav(p)[0] for p in paths]
retriever = model.build_retriever(signals, keys=paths)

# 文本 → 音频
hits = model.retrieve_by_text("children playing outside", retriever, k=5)
for h in hits:
    print(h.score, h.key)
```

## 评测

```python
from sonolingua.metrics import recall_at_k
from sonolingua.metrics.aggregate import evaluate_captions

# 检索
r1 = recall_at_k(rankings, relevants, k=1)

# 描述
scores = evaluate_captions(
    candidates=["a dog is barking"],
    references=[["a dog barks", "dog barking outside"]],
    metrics=["bleu", "rouge_l", "cider"],
)
```

## 数据 manifest

用 jsonl 描述语料，音频本身留在磁盘上：

```python
from sonolingua.data import Manifest, ManifestEntry

m = Manifest([
    ManifestEntry("clip_0001", "audio/clip_0001.wav",
                  captions=["a dog barks in the distance"],
                  labels=["urban park"]),
])
m.save("manifest.jsonl")

loaded = Manifest.load("manifest.jsonl")
for e in loaded:
    print(loaded.audio_path(e), e.captions)   # 相对路径按 manifest 所在目录解析
```

## 复现性

```python
from sonolingua.utils import seed_everything
seed_everything(0)
```

所有内置后端（编码器、投影、mock 语言模型）都由固定种子驱动，同一输入必得同一输出。
