# Datasheet — MovieLens (`ml-latest-small` e `ml-1m`)

## 1. Motivação

Dados de avaliação de filmes publicados pelo GroupLens (Universidade de Minnesota) para pesquisa
em sistemas de recomendação.

## 2. Composição

| Item | `ml-latest-small` | `ml-1m` |
|---|---|---|
| Avaliações | cerca de 100 mil | cerca de 1 milhão |
| Usuários | cerca de 600 | cerca de 6 mil |
| Filmes | cerca de 9 mil | cerca de 4 mil |
| Escala | 0,5 a 5 | 1 a 5 |

- Cada instância é uma nota de um usuário a um filme, com instante.
- Contrato: `src/schemas/dataset.py`.
- Relevante: nota maior ou igual a 4 (configurável).
- O `ml-1m` traz também `users.dat` (idade, gênero, ocupação, CEP). Este projeto **não lê** esse
  arquivo, por minimização de dados.

## 3. Coleta

Avaliações voluntárias no site MovieLens. Detalhes no `README.txt` de cada zip.

## 4. Pré-processamento

Tipagem, deduplicação por par usuário-filme (mantém a mais recente) e validação. O SHA-256 do zip
fica no `manifest.json` do snapshot e no JSON de métricas.

## 5. Usos

- Pretendidos: comparação de algoritmos e ensino.
- Desaconselhados: uso comercial sem autorização; inferir preferências do público brasileiro.
- Vieses: só há nota para o que a pessoa escolheu avaliar (ausência não aleatória); público
  predominantemente anglófono; concentração em filmes populares.

## 6. Distribuição e licença

Os dados não são versionados neste repositório. Os termos variam por versão e constam no
`README.txt` do zip; consulte-os antes de redistribuir ou usar além de pesquisa.
Página oficial: <https://grouplens.org/datasets/movielens/>.

## 7. Manutenção

Mantido pelo GroupLens. `ml-latest-small` pode ser atualizado; o hash identifica a versão usada.

## 8. LGPD

Os identificadores são pseudônimos fornecidos pela fonte. Não há tentativa de reidentificação.
Para dados reais de um serviço brasileiro seria preciso definir base legal, retenção e exclusão.
