"""Compara as melhorias de KNN na divisão compartilhada do projeto."""

import json
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import GridSearchCV, ParameterGrid, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from src.data import load_split
from src.data.download import sources
from src.data.schema import SAMPLING_METHODS, SEED
from src.models.knn import DEFAULT_GRID, evaluate, validation_folds
from src.models.knn_pso import particle_swarm
from src.models.knn_preparation import AGE_REPRESENTATIONS, audit_sampling, build_knn_pipeline
from src.models.knn_shap import export_explanations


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


def summarize_searches(results):
    grid_auc = {
        (result.age, result.sampling): result.best_auc
        for result in results if result.method == "grid"
    }
    summary, trials, convergence = [], [], []
    for result in results:
        scenario = {"metodo": result.method, "idade": result.age, "reamostragem": result.sampling}
        gap = grid_auc[(result.age, result.sampling)] - result.best_auc
        if gap < -1e-12:
            raise ValueError("A AUC do PSO excede a grade no mesmo espaço de busca")
        summary.append({
            **scenario,
            "melhor_auc": result.best_auc,
            "desvio_auc": float(np.std(result.scores[result.best_index])),
            "distancia_grade": max(0.0, gap),
            "configuracoes_unicas": len(result.scores),
            "segundos": result.elapsed_seconds,
            "parametros": result.best_params,
        })
        for index, scores in result.scores.items():
            trials.append({
                **scenario, "candidato": index, **result.candidates[index],
                "auc_media": float(np.mean(scores)),
                **{f"auc_fold_{i}": score for i, score in enumerate(scores, start=1)},
            })
        convergence.extend({**scenario, **entry} for entry in result.convergence)
    return summary, trials, convergence


def bagging_pipeline(winner):
    base = KNeighborsClassifier(metric="minkowski")
    base.set_params(**{key.removeprefix("model__"): value for key, value in winner.best_params.items()})
    bagging = BaggingClassifier(
        estimator=base, n_estimators=15, max_samples=0.8, bootstrap=True,
        random_state=SEED, n_jobs=1,
    )
    return build_knn_pipeline(bagging, winner.sampling, winner.age)


def fit_final(results, X, y, folds):
    # A ordem dos resultados define o desempate, priorizando a grade no mesmo cenário.
    selected = {
        method: max((r for r in results if r.method == method), key=lambda r: r.best_auc)
        for method in ("grid", "pso")
    }
    winner = max(results, key=lambda result: result.best_auc)
    models = {
        method: fit_selected(result, X, y)
        for method, result in selected.items()
    }
    comparison = {
        method: (result.age, result.sampling, result.best_auc)
        for method, result in selected.items()
    }

    bagging = bagging_pipeline(winner)
    bagging_auc = float(cross_val_score(
        bagging, X, y, cv=folds, scoring="roc_auc", n_jobs=1, error_score="raise",
    ).mean())
    comparison["bagging"] = (winner.age, winner.sampling, bagging_auc)
    models["bagging"] = bagging.fit(X, y)
    return comparison, winner, models


def compare_smote(winner, models, split):
    """Mantém vizinhos, distância, pesos e representação para isolar o SMOTE."""
    rows = []
    for sampling in ("none", "smote"):
        if winner.sampling == sampling:
            model = models[winner.method]
        else:
            model = make_pipeline(winner.age, sampling).set_params(**winner.best_params)
            model.fit(split.X_train, split.y_train)
        rows.append({
            "idade": winner.age, "reamostragem": sampling,
            **evaluate(model, split.X_test, split.y_test),
        })
    return rows


def run_improvements(raw_dir, results_dir):
    split = load_split(raw_dir)
    X, y = split.X_train, split.y_train
    folds = list(validation_folds().split(X, y))
    audit = audit_sampling(X, y, folds)
    results = search_scenarios(X, y, folds)
    summary, trials, convergence = summarize_searches(results)
    comparison, winner, models = fit_final(results, X, y, folds)
    best_overall = "bagging" if comparison["bagging"][2] > winner.best_auc else winner.method
    rows = [
        {
            "modelo": method, "idade": age, "reamostragem": sampling,
            "cv_auc": auc, **evaluate(models[method], split.X_test, split.y_test),
        }
        for method, (age, sampling, auc) in comparison.items()
    ]
    smote_rows = compare_smote(winner, models, split)

    output = Path(results_dir)
    metrics, artifacts = output / "metrics", output / "artifacts"
    for directory in (metrics, artifacts):
        directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).to_csv(metrics / "knn_balanceamento_folds.csv", index=False)
    pd.DataFrame(trials).to_csv(metrics / "knn_buscas.csv", index=False)
    pd.DataFrame(convergence).to_csv(metrics / "knn_pso_convergencia.csv", index=False)
    summary_rows = [
        {**row, "parametros": json.dumps(row["parametros"], sort_keys=True)} for row in summary
    ]
    pd.DataFrame(summary_rows).to_csv(metrics / "knn_comparacao_buscas.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(metrics / "knn_melhorias.csv", index=False)
    pd.DataFrame(smote_rows).to_csv(metrics / "knn_smote_comparacao.csv", index=False)
    shap_report = export_explanations(models[winner.method], X, split.X_test, output)
    report = {
        "shap": shap_report,
        "vencedor_individual": winner.method,
        "vencedor_geral": best_overall,
        "comparacao_smote": smote_rows,
        "parametros": winner.best_params,
        "resultados": rows,
        "buscas": summary,
        "semente": SEED,
        "fontes": sources(),
        "versoes": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "shap")},
        "folds": [
            {"treino": X.index[train].tolist(), "validacao": X.index[validation].tolist()}
            for train, validation in folds
        ],
        "n_teste": len(split.X_test),
    }
    joblib.dump(models[winner.method], artifacts / "knn_melhorias_individual.joblib")
    joblib.dump(models["bagging"], artifacts / "knn_melhorias_bagging.joblib")
    (metrics / "knn_melhorias.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(table.to_string(index=False))
    return table
