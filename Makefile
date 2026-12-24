.DEFAULT_GOAL := help
.PHONY: help setup data train evaluate explainer serve check docker-build docker-run

help: ## Show this list
	@grep -hE '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "%-14s %s\n", $$1, $$2}'

setup: ## Install everything
	uv sync --locked

data: ## Train the tokenizer and encode the stories
	uv run python -m tiny_gpt.data

train: ## Train and export; continues if it was interrupted
	uv run python -m tiny_gpt.train
	uv run python -m tiny_gpt.export

evaluate: ## Score on the test set and apply the quality gates
	uv run python -m tiny_gpt.evaluate

explainer: ## Refresh the numbers in docs/explainer.html
	uv run python docs/trace.py

serve: ## Run the API on port 8762
	uv run uvicorn --factory tiny_gpt.serve:create_app --port 8762 --no-access-log

check: ## Lint and test
	uv run ruff format --check .
	uv run ruff check .
	uv run pytest

docker-build: ## Build the server image
	docker build -t tiny-gpt .

docker-run: ## Run the image with the model mounted read-only
	docker run --rm --read-only --tmpfs /tmp --cap-drop ALL -p 127.0.0.1:8762:8000 -v "$(CURDIR)/artifacts/bundle:/model:ro" tiny-gpt
