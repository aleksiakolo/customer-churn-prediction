.PHONY: install install-dev test format lint precommit tune interpret docker-build docker-run clean

install:
	pip install -r requirements.txt

test:
	PYTHONPATH=src pytest tests

tune:
	PYTHONPATH=src churn tune --config configs/default.yaml

interpret:
	PYTHONPATH=src churn interpret --config configs/default.yaml

format:
	black src tests
	isort src tests

lint:
	ruff check src tests

precommit:
	pre-commit run --all-files

docker-build:
	docker build -t customer-churn-prediction .

docker-run:
	docker run --rm customer-churn-prediction

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
