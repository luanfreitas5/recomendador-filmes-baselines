# 🎬 Quanto um recomendador precisa ser sofisticado para vencer a popularidade?

![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue)
![Licença](https://img.shields.io/badge/c%C3%B3digo-MIT-green)

Comparação offline de recomendadores clássicos (aleatório, popularidade, item-kNN, ALS e BPR) no
MovieLens, com splits temporais, intervalos de confiança e métricas além da acurácia.

> **Resultado:** ainda não publicado. O pipeline não foi executado nesta versão; os números serão
> gerados em `reports/results_ml-latest-small.md`.

## 🎯 Problema

Um serviço de streaming que atua no Brasil precisa escolher os 10 filmes da vitrine inicial de cada
assinante. Antes de investir em um modelo complexo, a equipe de produto precisa saber:

- quanto a personalização ganha sobre "os mais populares";
- se o ganho vem à custa de esconder o catálogo (inclusive produções de nicho e nacionais);
- o que mostrar a quem acabou de assinar e a filmes recém-adicionados.

A métrica principal é o **NDCG@10**, porque a posição na vitrine importa.

> ⚠️ O cenário brasileiro define a **pergunta**, não os dados. O MovieLens reúne um público
> majoritariamente anglófono; os resultados não descrevem o consumidor brasileiro.

## 🗂️ Dados

| Item | Valor |
|---|---|
| Fonte | [GroupLens — MovieLens](https://grouplens.org/datasets/movielens/) |
| Versões | `ml-latest-small` (padrão, ~100 mil notas) ou `ml-1m` (~1 milhão) |
| Relevante | nota ≥ 4 |
| Documentação | [Datasheet](reports/datasheets/movielens.md) |

### Licença, termos de uso e atribuição

Os dados **não** são redistribuídos aqui: o script os baixa do GroupLens. Ao baixá-los, você aceita
os termos descritos no `README.txt` de cada zip. Em resumo: uso para pesquisa, sem sugerir endosso
da Universidade de Minnesota, com citação obrigatória e sem uso comercial sem permissão. As regras
de redistribuição variam entre as versões. A licença MIT deste repositório vale **só para o
código**.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
> *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19.
> <https://doi.org/10.1145/2827872>

## 🔬 Protocolo

- **Split principal:** últimas 20% interações de cada usuário para teste e 10% anteriores para
  validação.
- **Sensibilidade:** corte temporal global, que evita treinar com o futuro de outros usuários.
- **Ajuste:** hiperparâmetros escolhidos na validação; depois, novo ajuste em treino + validação.
- **Ranking completo**, sem negativos amostrados; itens já vistos são mascarados.
- **Métricas:** Recall@k, NDCG@k, MAP@k, cobertura, diversidade, novidade, popularidade média e
  fatia de cauda longa.
- **Incerteza:** IC 95% por bootstrap de usuários e diferença pareada contra a popularidade.
- **Cold-start:** simulação de usuários novos e avaliação de itens sem histórico
  ([decisões](docs/architecture.md)).

## 🔁 Reproduzir

Requisito: [uv](https://docs.astral.sh/uv/).

<!-- verify:start -->
```bash
uv sync
uv run python src/main.py --stage all
```
<!-- verify:end -->

Outras opções:

```bash
uv run python src/main.py --stage prepare            # só os dados
uv run python src/main.py --stage all --dataset ml-1m
uv run pytest --cov
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

Com `make`: `make install`, `make all`, `make check`.

## 📊 Saídas

| Arquivo | Conteúdo |
|---|---|
| `reports/results_<dataset>.md` | Tabela final, fatias e cold-start |
| `reports/metrics/<dataset>.json` | Métricas, parâmetros e linhagem |
| `reports/figures/` | NDCG com IC, cobertura × NDCG e curva de cold-start |

## 🧱 Estrutura

```text
configs/    parâmetros em YAML, validados com Pydantic
data/       bronze, silver, gold (fora do Git)
src/        data, schemas, models, metrics, evaluation, experiment, pipelines
tests/      unidade, propriedades, comportamento e integração (dados sintéticos)
notebooks/  exploração
reports/    resultados, datasheet e model card
```

## ⚠️ Limitações

**Do feedback:**

- As notas são explícitas, mas só existem para filmes que a pessoa escolheu avaliar (ausência não
  aleatória).
- Ao binarizar em nota ≥ 4, perde-se intensidade, e a escala varia entre pessoas.
- Não há sinais implícitos reais (cliques, tempo assistido, abandono) nem log de impressões.
- Ausência de nota não significa rejeição.

**Da avaliação:**

- Métricas offline não medem impacto no negócio; é preciso um teste A/B.
- O instante registrado é o da avaliação, não o de quando o filme foi assistido.
- No split por usuário, o treino contém interações de terceiros posteriores ao teste.
- O perfil de gêneros é um baseline simples para itens novos.
- ALS e BPR rodam em uma thread para reprodutibilidade, o que os torna mais lentos.

## 📄 Licença

Código sob MIT — ver [LICENSE](LICENSE). Dados sob os termos do GroupLens.
