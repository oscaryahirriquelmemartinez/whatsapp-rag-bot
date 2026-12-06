.PHONY: lint typecheck test eval verify gate

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy --strict src

test:
	uv run pytest tests -q

eval:
	uv run python -m src.evals

verify: lint typecheck test

gate: verify eval
