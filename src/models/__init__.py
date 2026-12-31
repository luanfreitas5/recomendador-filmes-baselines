"""Modelos de recomendação.

Módulos
-------
base
    Interface ``Recommender``.
baselines
    Aleatório, popularidade e popularidade recente.
item_knn
    Vizinhança item-item (cosseno com encolhimento).
matrix_factorization
    ALS e BPR (biblioteca ``implicit``).
factory
    ``build_model``: cria o modelo pelo nome.
"""
