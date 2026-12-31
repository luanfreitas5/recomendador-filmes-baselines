# Changelog

Formato [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) com [SemVer](https://semver.org/lang/pt-BR/).

## [Não lançado]

### Adicionado

- Ingestão idempotente do MovieLens (`ml-latest-small` e `ml-1m`) com manifesto e hash.
- Splits temporais por usuário e global, com contratos de dados.
- Modelos: aleatório, popularidade, popularidade recente, item-kNN, ALS e BPR.
- Métricas de ranking e além da acurácia, com IC por bootstrap de usuários.
- Análise de cold-start de usuários e de itens.
