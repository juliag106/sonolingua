.PHONY: install lint format test cov clean

install:
	pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .
	mypy sonolingua

format:
	ruff check --fix .
	ruff format .

test:
	pytest

cov:
	pytest --cov=sonolingua --cov-report=term-missing

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
