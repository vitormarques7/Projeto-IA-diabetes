"""Verifica o protocolo estendido com dados sintéticos e execução local."""

from sklearn.model_selection import StratifiedKFold

from src.models.knn_preparation import audit_sampling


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
