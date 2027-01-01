.PHONY: install data train all lint format typecheck security quality test check docs clean

install:  ## Instala dependências do projeto
	uv sync --all-groups
	uv run pre-commit install --hook-type pre-commit --hook-type commit-msg

export:  ## Exporta requirements.txt (para quem usa pip)
	uv export --no-hashes -o requirements.txt

data:  ## Prepara os dados para o treinamento
	uv run python src/main.py --stage prepare

train:  ## Treina o modelo
	uv run python src/main.py --stage evaluate

all:  ## Executa todas as etapas do pipeline (preparação dos dados, treinamento e avaliação)
	uv run python src/main.py --stage all

lint:  ## Executa verificações de linting e formatação de código
	uv run ruff check src tests
	uv run ruff format --check src tests

format:  ## Formata o código automaticamente
	uv run ruff check --fix src tests
	uv run ruff format src tests

typecheck:  ## Executa verificações de tipagem estática
	uv run basedpyright

security:  ## Executa verificações de segurança
	uv run --group quality bandit -c pyproject.toml -r src
	uv export --frozen --all-groups --no-hashes --no-emit-project -o req-audit.txt
	uv run --group quality python scripts/audit_dependencies.py -r req-audit.txt --no-deps --disable-pip

quality:  ## Executa verificações de qualidade do código
	uv run --group quality vulture
	uv run --group quality xenon --max-absolute B --max-modules B --max-average A src
	uv run --group quality interrogate src

test:  ## Executa os testes unitários e gera relatório de cobertura
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck security quality test  ## Executa todas as verificações de qualidade do código, incluindo linting, tipagem, segurança e testes

docs:  ## Gera a documentação do projeto e inicia um servidor local para visualização
	uv run --group docs mkdocs serve

clean:  ## Remove arquivos temporários e de cache do projeto
	rm -rf req-audit.txt .pytest_cache .ruff_cache .coverage htmlcov site
