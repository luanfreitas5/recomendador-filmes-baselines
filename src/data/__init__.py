"""Ingestão, limpeza, divisão e indexação dos dados.

Módulos
-------
downloader
    ``download_dataset``: snapshot imutável do MovieLens em ``data/bronze``.
loader
    ``load_ratings`` e ``load_movies``: bronze para silver.
splitter
    ``split_per_user`` e ``split_global``: splits temporais.
interactions
    ``build_interaction_data``: matrizes esparsas do treino.
"""
