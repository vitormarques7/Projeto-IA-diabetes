"""Compara as melhorias de KNN na divisão compartilhada do projeto."""

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, ParameterGrid, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from src.data import load_split
from src.data.schema import SAMPLING_METHODS
from src.models.knn import DEFAULT_GRID, evaluate, validation_folds
from src.models.knn_pso import particle_swarm
from src.models.knn_preparation import AGE_REPRESENTATIONS, audit_sampling, build_knn_pipeline


@dataclass
class SearchResult:
    method: str
    age: str
    sampling: str
    candidates: tuple
    scores: dict
    elapsed_seconds: float
    convergence: tuple = ()

    @property
    def best_index(self):
        # A grade fornece uma ordem fixa para o desempate intra-cenário.
        return max(self.scores, key=lambda i: (float(np.mean(self.scores[i])), -i))

    @property
    def best_auc(self):
        return float(np.mean(self.scores[self.best_index]))

    @property
    def best_params(self):
        return self.candidates[self.best_index]


def make_pipeline(age, sampling, *, memory=None):
    return build_knn_pipeline(KNeighborsClassifier(metric="minkowski"), sampling, age, memory=memory)


def search_grid(X, y, folds, age, sampling, candidates, memory):
    grid = [{name: [value] for name, value in params.items()} for params in candidates]
    search = GridSearchCV(
        make_pipeline(age, sampling, memory=memory), grid,
        scoring="roc_auc", cv=folds, refit=False, n_jobs=1, error_score="raise",
    )
    started = perf_counter()
    search.fit(X, y)
    elapsed = perf_counter() - started
    scores = {
        i: tuple(float(search.cv_results_[f"split{fold}_test_score"][i]) for fold in range(len(folds)))
        for i in range(len(candidates))
    }
    return SearchResult("grid", age, sampling, candidates, scores, elapsed)


def search_pso(X, y, folds, age, sampling, candidates, memory):
    pipeline = make_pipeline(age, sampling, memory=memory)

    def fitness(params):
        candidate = clone(pipeline).set_params(**params)
        return tuple(float(score) for score in cross_val_score(
            candidate, X, y, cv=folds, scoring="roc_auc", n_jobs=1, error_score="raise",
        ))

    started = perf_counter()
    scores, convergence = particle_swarm(candidates, fitness)
    return SearchResult("pso", age, sampling, candidates, scores, perf_counter() - started, convergence)


def search_scenarios(X, y, folds, grid=DEFAULT_GRID):
    candidates = tuple(ParameterGrid(grid))
    results = []
    for age, sampling in product(AGE_REPRESENTATIONS, SAMPLING_METHODS):
        print(f"Buscando KNN: idade={age}, reamostragem={sampling}", flush=True)
        # O cache reaproveita apenas o pré-processamento do mesmo treino de fold.
        for search in (search_grid, search_pso):
            with TemporaryDirectory(prefix="knn-search-") as cache:
                results.append(search(X, y, folds, age, sampling, candidates, cache))
    return results


def fit_selected(result, X, y):
    model = make_pipeline(result.age, result.sampling)
    return model.set_params(**result.best_params).fit(X, y)


def run_improvements(raw_dir, results_dir):
    split = load_split(raw_dir)
    X, y = split.X_train, split.y_train
    folds = list(validation_folds().split(X, y))
    audit = audit_sampling(X, y, folds)
    results = search_scenarios(X, y, folds)
    winner = max(results, key=lambda result: result.best_auc)
    model = fit_selected(winner, X, y)
    row = {
        "modelo": winner.method, "idade": winner.age, "reamostragem": winner.sampling,
        "cv_auc": winner.best_auc, **evaluate(model, split.X_test, split.y_test),
    }
    output = Path(results_dir)
    metrics, artifacts = output / "metrics", output / "artifacts"
    for directory in (metrics, artifacts):
        directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).to_csv(metrics / "knn_balanceamento_folds.csv", index=False)
    pd.DataFrame([row]).to_csv(metrics / "knn_melhorias.csv", index=False)
    (metrics / "knn_melhorias.json").write_text(
        json.dumps({"selecionado": row, "parametros": winner.best_params}, indent=2, allow_nan=False)
        + "\n", encoding="utf-8",
    )
    joblib.dump(model, artifacts / "knn_melhorias_individual.joblib")
    print(pd.DataFrame([row]).to_string(index=False))
    return row
