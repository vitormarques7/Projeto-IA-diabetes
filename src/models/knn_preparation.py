"""Cenários exclusivos do experimento estendido de KNN."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder

from src.data.schema import SAMPLING_METHODS
from src.preprocessing import ClinicalPreprocessor, build_pipeline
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


AGE_REPRESENTATIONS = ("anos", "ordinal", "onehot")
AGE_CUTS = (30, 45, 60)


def age_bands(X):
    """Faixas [<30, 30–44, 45–59, 60+] para idades inclusive fracionárias."""
    return np.searchsorted(AGE_CUTS, np.asarray(X), side="right")


def age_encoder(representation):
    if representation == "anos":
        return "passthrough"
    categories = [list(range(len(AGE_CUTS) + 1))]
    if representation == "ordinal":
        encoder = OrdinalEncoder(categories=categories)
    elif representation == "onehot":
        encoder = OneHotEncoder(categories=categories, sparse_output=False)
    else:
        raise ValueError(f"Representação de idade desconhecida: {representation}")
    age_steps = Pipeline([
        ("faixa", FunctionTransformer(age_bands, feature_names_out="one-to-one")),
        ("encoder", encoder),
    ])
    return ColumnTransformer(
        [("idade", age_steps, ["Age"])], remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_knn_pipeline(estimator, sampling, representation, *, memory=None):
    """Reutiliza a pipeline da equipe e muda apenas a representação da idade."""
    pipeline = build_pipeline(estimator, sampling)
    pipeline.steps.insert(2, ("age", age_encoder(representation)))
    pipeline.memory = None if memory is None else str(memory)
    return pipeline
