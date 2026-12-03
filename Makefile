.PHONY: lint typecheck test verify

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy --strict src

test:
	uv run pytest tests -q

verify: lint typecheck test
