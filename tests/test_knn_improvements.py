"""Verifica o protocolo estendido com dados sintéticos e execução local."""

import pytest
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from src.models.knn_preparation import age_bands, age_encoder, audit_sampling, build_knn_pipeline


def test_sampling_audit_uses_only_fold_training(split):
    X, y = split.X_train, split.y_train
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(X, y))
    rows = audit_sampling(X, y, folds)
    assert len(rows) == 9
    for row in rows:
        train, validation = folds[row["fold"] - 1]
        for label in (0, 1):
            assert row[f"treino_antes_{label}"] == (y.iloc[train] == label).sum()
            assert row[f"validacao_{label}"] == (y.iloc[validation] == label).sum()
        if row["reamostragem"] == "none":
            assert row["treino_depois_1"] == row["treino_antes_1"]
        if row["reamostragem"] == "smote":
            assert row["treino_depois_1"] == row["treino_depois_0"]
            assert row["treino_depois_0"] == row["treino_antes_0"]


def test_age_bands_at_boundaries():
    actual = age_bands([[21], [29.9], [30], [45], [60], [81]])
    assert actual.ravel().tolist() == [0, 0, 1, 2, 3, 3]


@pytest.mark.parametrize(("representation", "width"), [("anos", 7), ("ordinal", 7), ("onehot", 10)])
def test_age_encoding_replaces_only_age_and_keeps_columns(split, representation, width):
    model = build_knn_pipeline(KNeighborsClassifier(n_neighbors=3), "smote", representation)
    model.fit(split.X_train, split.y_train)
    clinical = model.named_steps["clinical"].transform(split.X_test)
    if representation == "onehot":
        # A última faixa continua disponível mesmo quando só há jovens no fit.
        age = age_encoder("onehot").fit(clinical.assign(Age=21))
        encoded = age.transform(clinical.assign(Age=60))
        assert encoded["Age_3"].eq(1).all()
        assert encoded.filter(like="Age_").sum(axis=1).eq(1).all()
        assert "Age" not in encoded
    assert model.named_steps["model"].n_features_in_ == width
    assert model.predict(split.X_test).shape == (len(split.X_test),)
    assert set(model.named_steps["clinical"].fit_patient_ids_).isdisjoint(split.X_test.index)


def test_extended_grid_uses_same_folds_and_tie_order(split, tmp_path):
    from src.models.knn import validation_folds
    from src.models.knn_experiment import search_grid

    X, y = split.X_train, split.y_train
    folds = list(validation_folds().split(X, y))
    candidates = ({"model__n_neighbors": 3, "model__p": 1},) * 2
    result = search_grid(X, y, folds, "onehot", "smote", candidates, tmp_path)
    assert result.best_index == 0
    assert result.scores[0] == result.scores[1]
    assert len(result.scores[0]) == 3
    assert 0 <= result.best_auc <= 1


def test_pso_reuses_trials_and_is_reproducible():
    from src.models.knn_pso import particle_swarm

    candidates = tuple({"neighbors": k, "p": p} for k in range(3, 15) for p in (1, 2))
    trials = []

    def fitness(params):
        trials.append(params)
        return ((params["neighbors"] + params["p"]) / 20,)

    first = particle_swarm(candidates, fitness)
    assert len(trials) == len(first[0]) <= 32
    assert len(first[1]) == 4
    assert [row["melhor_auc"] for row in first[1]] == sorted(
        row["melhor_auc"] for row in first[1]
    )
    trials.clear()
    assert particle_swarm(candidates, fitness) == first


def test_pso_and_grid_score_identical_candidates_equally(split, tmp_path):
    from src.models.knn import validation_folds
    from src.models.knn_experiment import search_grid, search_pso

    X, y = split.X_train, split.y_train
    folds = list(validation_folds().split(X, y))
    candidates = tuple({"model__n_neighbors": k, "model__p": p} for k in (3, 5) for p in (1, 2))
    grid = search_grid(X, y, folds, "ordinal", "smote", candidates, tmp_path / "grid")
    pso = search_pso(X, y, folds, "ordinal", "smote", candidates, tmp_path / "pso")
    assert pso.best_auc <= grid.best_auc
    for index, scores in pso.scores.items():
        assert scores == pytest.approx(grid.scores[index], abs=1e-12)


def test_search_summary_reports_cost_and_gap():
    from src.models.knn_experiment import SearchResult, summarize_searches

    candidates = ({"model__n_neighbors": 3}, {"model__n_neighbors": 5})
    grid = SearchResult("grid", "anos", "none", candidates, {0: (0.8,), 1: (0.7,)}, 2.5)
    pso = SearchResult("pso", "anos", "none", candidates, {1: (0.7,)}, 1.5, ({"rodada": 1},))
    summary, trials, convergence = summarize_searches([grid, pso])
    assert summary[1]["distancia_grade"] == pytest.approx(0.1)
    assert summary[1]["configuracoes_unicas"] == 1
    assert summary[1]["segundos"] == 1.5
    assert trials[2]["auc_fold_1"] == 0.7
    assert convergence[0]["metodo"] == "pso"


def test_exact_shap_reconstructs_positive_probability_and_exports(split, tmp_path):
    import pandas as pd

    from src.models.knn_shap import export_explanations

    model = build_knn_pipeline(KNeighborsClassifier(n_neighbors=5), "smote", "onehot")
    model.fit(split.X_train, split.y_train)
    test = split.X_test.iloc[:3]
    report = export_explanations(model, split.X_train, test, tmp_path)
    assert len(report["referencia_treino"]) == 32
    assert set(report["referencia_treino"]).issubset(split.X_train.index)
    assert report["n_explica"] == 3
    assert report["caso_waterfall"] == min(test.index)
    assert report["erro_max_aditividade"] <= 1e-6
    contributions = pd.read_csv(tmp_path / "metrics" / "knn_shap_valores.csv")
    assert contributions["probabilidade"].to_numpy() == pytest.approx(
        model.predict_proba(test.sort_index())[:, 1], abs=1e-6,
    )
    assert (tmp_path / "figures" / "knn_shap_importancia.png").stat().st_size > 0
    assert (tmp_path / "figures" / "knn_shap_waterfall.png").stat().st_size > 0


def test_bagging_uses_selected_knn_and_survives_serialization(split, tmp_path):
    import joblib
    import numpy as np

    from src.models.knn import validation_folds
    from src.models.knn_experiment import SearchResult, fit_final

    X, y = split.X_train, split.y_train
    folds = list(validation_folds().split(X, y))
    candidates = ({"model__n_neighbors": 5, "model__weights": "distance", "model__p": 1},)
    results = [
        SearchResult(method, "onehot", "smote", candidates, {0: (0.8, 0.81, 0.82)}, 1.0)
        for method in ("grid", "pso")
    ]
    comparison, winner, models = fit_final(results, X, y, folds)
    assert winner.method == "grid"
    assert 0 <= comparison["bagging"][2] <= 1
    for method in ("grid", "bagging"):
        model = models[method]
        assert set(model.named_steps["clinical"].fit_patient_ids_) == set(X.index)
        path = tmp_path / f"{method}.joblib"
        joblib.dump(model, path)
        np.testing.assert_allclose(
            joblib.load(path).predict_proba(split.X_test), model.predict_proba(split.X_test),
        )
    bagging = models["bagging"].named_steps["model"]
    assert len(bagging.estimators_) == 15
    assert all(est.n_neighbors == 5 and est.weights == "distance" and est.p == 1
               for est in bagging.estimators_)
    assert len(bagging.estimators_samples_[0]) == int(0.8 * (2 * y.value_counts().max()))
