"""Explica a probabilidade de diabetes em unidades de probabilidade."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.schema import FEATURES, SEED


def explain_knn(model, X_train, X_test):
    import shap

    # Explicamos as sete variáveis depois da imputação. A função explicada
    # ainda aplica o encoder e a escala ajustados, quando pertinentes.
    clinical = model.named_steps["clinical"]
    train_sample = X_train.sample(n=min(32, len(X_train)), random_state=SEED)
    background = clinical.transform(train_sample)
    explained = clinical.transform(X_test.sort_index())
    predictor = model[2:]
    positive = list(model.classes_).index(1)

    def predict_positive(values):
        frame = pd.DataFrame(values, columns=FEATURES)
        return predictor.predict_proba(frame)[:, positive]

    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(
        predict_positive, masker, algorithm="exact", feature_names=FEATURES,
    )
    explanation = explainer(explained)
    probabilities = model.predict_proba(X_test.sort_index())[:, positive]
    reconstructed = explanation.base_values + explanation.values.sum(axis=1)
    if not np.allclose(reconstructed, probabilities, atol=1e-6, rtol=0):
        raise ValueError("A soma das contribuições SHAP divergiu da probabilidade prevista")

    return explanation, background.index, explained.index, probabilities


def export_explanations(model, X_train, X_test, results_dir):
    import matplotlib
    import shap

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    explanation, background_ids, explained_ids, probabilities = explain_knn(
        model, X_train, X_test,
    )
    output = Path(results_dir)
    figures, metrics = output / "figures", output / "metrics"
    figures.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)

    contributions = pd.DataFrame(explanation.values, columns=FEATURES, index=explained_ids)
    contributions.index.name = "patient_id"
    contributions.assign(
        valor_base=explanation.base_values, probabilidade=probabilities,
    ).to_csv(metrics / "knn_shap_valores.csv")
    importance = contributions.abs().mean().sort_values()
    importance.sort_values(ascending=False).rename("shap_abs_medio").to_csv(
        metrics / "knn_shap_importancia.csv",
    )

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    importance.plot.barh(ax=ax, color="#247a8a")
    ax.set_xlabel("Magnitude média da contribuição para a probabilidade")
    ax.set_title("KNN · Importância global por SHAP")
    fig.savefig(figures / "knn_shap_importancia.png", dpi=150)
    plt.close(fig)

    # O gráfico compartilhável omite valores clínicos individuais.
    case = shap.Explanation(
        values=explanation.values[0], base_values=explanation.base_values[0],
        feature_names=FEATURES,
    )
    shap.plots.waterfall(case, max_display=len(FEATURES), show=False)
    fig = plt.gcf()
    fig.savefig(figures / "knn_shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "referencia_treino": background_ids.tolist(),
        "n_explica": len(explained_ids),
        "caso_waterfall": explained_ids[0],
        "erro_max_aditividade": float(np.max(np.abs(
            explanation.base_values + explanation.values.sum(axis=1) - probabilities
        ))),
    }
