import numpy as np
import pyswarms as ps
import shap
import matplotlib.pyplot as plt

from sklearn import tree
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report,
    roc_auc_score
)

from src.data.loader import load_split
from src.preprocessing.pipeline import build_pipeline


print("\nÁRVORE DE DECISÃO - SMOTE + PSO AMPLIADO")

split = load_split()

X_treino = split.X_train
y_treino = split.y_train

X_test = split.X_test
y_test = split.y_test


criterion_options = ["gini", "entropy", "log_loss"]


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=0
)

def objective_function(particles):

    costs = []

    for particle in particles:

        values = np.rint(particle).astype(int)

        max_depth = None if values[0] == 21 else int(values[0])

        min_samples_leaf = int(values[1])
        min_samples_split = int(values[2])

        criterion_index = int(np.clip(values[3], 0, 2))
        criterion = criterion_options[criterion_index]

        params = {
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "min_samples_split": min_samples_split,
            "criterion": criterion,
            "random_state": 0
        }

        model = tree.DecisionTreeClassifier(**params)

        pipeline = build_pipeline(
            estimator=model,
            sampling="smote"
        )

        scores = cross_val_score(
            pipeline,
            X_treino,
            y_treino,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            error_score="raise"
        )

        costs.append(-scores.mean())

    return np.array(costs)

np.random.seed(0)

options = {
    "c1": 0.5,
    "c2": 0.3,
    "w": 0.9
}

bounds = (
    np.array([2, 1, 2, 0]),
    np.array([21, 100, 100, 2])
)

optimizer = ps.single.GlobalBestPSO(
    n_particles=10,
    dimensions=4,
    options=options,
    bounds=bounds
)

print("\nExecutando PSO...")

best_cost, best_position = optimizer.optimize(
    objective_function,
    iters=20
)


best_values = np.rint(best_position).astype(int)

max_depth = None if best_values[0] == 21 else int(best_values[0])

criterion_index = int(np.clip(best_values[3], 0, 2))

best_params = {
    "max_depth": max_depth,
    "min_samples_leaf": int(best_values[1]),
    "min_samples_split": int(best_values[2]),
    "criterion": criterion_options[criterion_index]
}

print("\nMelhores parâmetros encontrados pelo PSO:")
print(best_params)

print("\nMelhor AUC na validação:", -best_cost)


dt = tree.DecisionTreeClassifier(
    **best_params,
    random_state=0
)

final_pipeline = build_pipeline(
    estimator=dt,
    sampling="smote"
)

final_pipeline.fit(X_treino, y_treino)


print("\nTraining Accuracy:", final_pipeline.score(X_treino, y_treino))
print("Testing Accuracy:", final_pipeline.score(X_test, y_test))

X_test_prediction = final_pipeline.predict(X_test)

print("\nRelatório de classificação:")
print(classification_report(
    y_test,
    X_test_prediction,
    zero_division=0
))

X_test_probability = final_pipeline.predict_proba(X_test)[:, 1]

print("AUC:", roc_auc_score(y_test, X_test_probability))


clinical = final_pipeline.named_steps["clinical"]
scaler = final_pipeline.named_steps["scale"]

X_test_clinical = clinical.transform(X_test)
X_test_scaled = scaler.transform(X_test_clinical)


explainer = shap.TreeExplainer(
    final_pipeline.named_steps["model"]
)

shap_values = explainer(X_test_scaled)


if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]


shap.plots.bar(shap_values)
shap.plots.beeswarm(shap_values)

plt.show()