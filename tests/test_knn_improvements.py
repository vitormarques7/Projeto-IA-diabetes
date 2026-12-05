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
