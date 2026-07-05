# API 参考

只列公开接口。完整签名以源码 docstring 为准。

## 顶层

### `SonoLingua(config=None, language_model=None)`

门面对象，组装前端、编码器、桥接与语言模型。

| 方法 | 说明 |
|------|------|
| `embed_audio(signal) -> np.ndarray` | 波形 → 片段嵌入 |
| `embed_text(text) -> np.ndarray` | 文本 → 嵌入 |
| `caption(signal, context=None) -> str` | 生成一句描述 |
| `tag_scene(signal, top_n=3) -> list[SceneScore]` | 零样本场景标注 |
| `build_retriever(signals, keys=None) -> AudioTextRetriever` | 建立音频检索库 |
| `retrieve_by_text(query, retriever, k=5) -> list[RetrievalHit]` | 文本检索音频 |

### 配置

- `SonoLinguaConfig(features, encoder, seed)`
- `FeatureConfig(sample_rate, n_fft, hop_length, win_length, n_mels, f_min, f_max, window)`
- `EncoderConfig(name, embed_dim)`

## features

- `log_mel_spectrogram(signal, config=None) -> np.ndarray`
- `stft(signal, n_fft, hop_length, win_length=None, window="hann", center=True)`
- `mel_filterbank(sample_rate, n_fft, n_mels, f_min=0.0, f_max=None)`

## encoders

- `AcousticEncoder`（抽象基类）：`embed_dim`、`encode(features)`、`encode_batch(batch)`
- `ConvEncoder(n_mels=64, embed_dim=256, hidden_dim=128, kernel_size=5, seed=0)`
- `register(name, factory)` / `build(name, **kwargs)` / `available()`

## text

- `HashingTextEncoder(embed_dim=256)`：`encode(text)`、`encode_batch(texts)`
- `tokenize(text) -> list[str]`

## bridge

- `LinearProjector(in_dim, out_dim, seed=0, bias=True)`：`project(x, normalize=True)`、`fit_closed_form(audio, text, ridge=1e-3)`
- `SoftPromptAdapter(embed_dim, n_tokens=4, seed=0)`：`expand(embedding)`

## llm

- `LanguageModel`（协议）：`generate(prompt, prefix=None, config=None) -> str`
- `GenerationConfig(max_tokens=20, temperature=1.0, top_k=0, seed=0)`
- `MockLanguageModel(vocab_bias=0)`

## tasks

- `AudioTextRetriever(embeddings, keys=None)`：`query(embedding, k=5)`、`query_matrix(embeddings, k=5)`
- `ZeroShotSceneTagger(text_encoder, labels=None, temperature=0.5)`：`tag(audio_embedding, top_n=None)`
- `CaptionGenerator(projector, language_model, adapter=None)`：`describe(...)`、`describe_batch(...)`

## metrics

- `recall_at_k(rankings, relevants, k)`、`mean_reciprocal_rank(...)`、`mean_average_precision(...)`
- `bleu(candidate, references, max_n=4)`、`rouge_l(candidate, references, beta=1.2)`、`cider(candidate, references, max_n=4)`
- `evaluate_captions(candidates, references, metrics=None) -> dict[str, float]`

## data

- `read_wav(path) -> (signal, sample_rate)`、`write_wav(path, signal, sample_rate)`
- `Manifest`、`ManifestEntry`
