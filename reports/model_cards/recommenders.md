# Model Card — Recomendadores clássicos v0.1.0

**Status:** DRAFT. **Pendente:** análise quantitativa (executar o pipeline).

## Detalhes

- Modelos: aleatório, popularidade, popularidade recente, item-kNN, ALS e BPR.
- Linhagem (Git, hash dos dados, versões, seed): `reports/metrics/<dataset>.json`.
- Licença do código: MIT. Os dados têm licença própria (ver datasheet).

## Uso pretendido

Referência offline para decidir se um modelo mais complexo vale o custo.

## Fora do escopo

- Produção com usuários reais sem teste A/B.
- Qualquer conclusão sobre o público brasileiro a partir do MovieLens.

## Métricas

NDCG@10 é a principal: a posição importa em uma vitrine curta. Recall@10 e MAP@10 complementam.
Cobertura, diversidade, novidade e popularidade média medem concentração da exposição.

## Análise quantitativa

TODO: ver `reports/results_<dataset>.md` após a execução.

## Ética e fairness

Não há atributos sensíveis no treino. O risco principal é o viés de popularidade, que reduz a
exposição de filmes de nicho (inclusive produções nacionais, em um cenário brasileiro).

## Limitações e monitoramento

- Feedback explícito filtrado por limiar, tratado como implícito.
- Sem log de impressões: não é possível corrigir viés de exposição.
- Em produção: monitorar cobertura, concentração e proporção de itens e usuários novos.
