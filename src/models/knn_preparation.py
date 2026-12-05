"""Cenários exclusivos do experimento estendido de KNN."""

from src.data.schema import SAMPLING_METHODS
from src.preprocessing import ClinicalPreprocessor
from src.preprocessing.pipeline import make_sampler


def audit_sampling(X, y, folds):
    """Mede a reamostragem após a imputação de cada treino de validação."""
    rows = []
    for fold, (train_indices, validation_indices) in enumerate(folds, start=1):
        X_train = X.iloc[train_indices]
        y_train = y.iloc[train_indices]
        y_validation = y.iloc[validation_indices]
        clinical = ClinicalPreprocessor().fit_transform(X_train)
        for sampling in SAMPLING_METHODS:
            sampler = make_sampler(sampling)
            resampled = y_train
            if sampler != "passthrough":
                _, resampled = sampler.fit_resample(clinical, y_train)
            rows.append({
                "fold": fold,
                "reamostragem": sampling,
                **_class_counts(y_train, "treino_antes"),
                **_class_counts(resampled, "treino_depois"),
                **_class_counts(y_validation, "validacao"),
            })
    return rows


def _class_counts(y, prefix):
    counts = y.value_counts()
    return {f"{prefix}_{label}": int(counts.get(label, 0)) for label in (0, 1)}
