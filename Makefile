.PHONY: install data train all lint format typecheck security quality test check docs clean

install:
	uv sync --all-groups
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

data:
	uv run python src/main.py --stage prepare

train:
	uv run python src/main.py --stage evaluate

all:
	uv run python src/main.py --stage all

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff check --fix src tests
	uv run ruff format src tests

typecheck:
	uv run basedpyright

security:
	uv run --group quality bandit -c pyproject.toml -r src
	uv export --frozen --all-groups --no-hashes --no-emit-project -o req-audit.txt
	uv run --group quality pip-audit -r req-audit.txt --no-deps --disable-pip

quality:
	uv run --group quality vulture
	uv run --group quality xenon --max-absolute B --max-modules B --max-average A src
	uv run --group quality interrogate src

test:
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck security quality test

docs:
	uv run --group docs mkdocs serve

clean:
	rm -rf req-audit.txt .pytest_cache .ruff_cache .coverage htmlcov site
