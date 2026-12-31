# Decisões de projeto

## Fluxo

`bronze` (zip imutável + manifesto) → `silver` (Parquet validado) → `gold` (splits) →
modelos → avaliador único → `reports/`.

## Splits

| Opção | Vantagem | Limite |
|---|---|---|
| Por usuário (principal) | Avalia quase todos os usuários | O treino contém o "futuro" de outros usuários |
| Corte global (sensibilidade) | Reproduz o momento da implantação | Muitos usuários do teste são novos |

Os dois são executados. Se a ordem dos modelos mudar entre eles, vale a leitura do corte global
para decisões de implantação.

## Feedback

Treino com notas maiores ou iguais a 4 (`train_mode: positive`); `all` e `rating` são
alternativas. Toda interação vista é mascarada no ranking, inclusive as de nota baixa.
Ausência de nota não é rejeição.

## Cold-start

- **Usuário sem positivos:** recebe a lista de popularidade.
- **Usuário com poucas interações:** simulação truncando o histórico de 20% dos usuários a
  0, 1, 3, 5 e 10 interações, com novo ajuste. A lista não mascara o que foi truncado.
- **Item novo:** filtragem colaborativa não o pontua; um perfil de gêneros ordena os itens
  novos e é comparado ao acaso. Relevantes novos contam como erro na tabela principal.

## Métricas

Denominador de Recall, NDCG e MAP: `min(k, relevantes)`. Cobertura é reportada sem intervalo,
pois o bootstrap de usuários a subestima.

## Item-kNN próprio

Implementado com `scipy` para ter encolhimento explícito e testável. ALS, BPR e a ponderação BM25
vêm da biblioteca `implicit`.

## Fora do escopo

Cornac e RecBole (opcionais no enunciado) e modelos neurais.
