# 贡献指南

欢迎 issue 和 PR。这是一个研究向的开源项目，节奏不快，但会认真看每一条反馈。

## 开发环境

```bash
git clone https://github.com/juliag106/sonolingua.git
cd sonolingua
pip install -e ".[dev]"
pre-commit install
```

## 提交前检查

```bash
ruff check .
ruff format --check .
mypy sonolingua
pytest
```

`pre-commit` 会在 commit 时自动跑前几项。CI 会在 Python 3.9–3.12 上重跑。

## 代码约定

- 保持核心只依赖 NumPy；重后端（torch / transformers）一律走可选 extras 并延迟导入。
- 公开函数写类型标注与 docstring；注释只解释「为什么」，不复述「做了什么」。
- 新代码配套测试，新增模块至少有一个对应的 `tests/test_*.py`。
- 提交信息不强制某种格式，能说清改动即可。

## 加一个声学编码器

1. 在 `sonolingua/encoders/` 下实现 `AcousticEncoder` 子类。
2. 在 `encoders/__init__.py` 里 `register("your-name", YourEncoder)`。
3. 加测试验证嵌入形状、确定性与注册可用。

## 报告问题

请附最小可复现代码、SonoLingua 与 Python 版本、是否安装了可选后端。
