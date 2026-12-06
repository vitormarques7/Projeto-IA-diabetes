
import shap
import matplotlib.pyplot as plt

from sklearn import tree
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    classification_report,
    roc_auc_score
)

from src.data.loader import load_split
from src.preprocessing.pipeline import build_pipeline


print("\nÁRVORE DE DECISÃO - SMOTE + GRID SEARCH")


# 1. Carregar os dados BRUTOS
split = load_split()

X_treino = split.X_train
y_treino = split.y_train

X_test = split.X_test
y_test = split.y_test


# 2. Configurar validação cruzada
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=0
)


# 3. Criar o modelo
dt = tree.DecisionTreeClassifier(
    random_state=0
)

pipeline = build_pipeline(
    estimator=dt,
    sampling="smote"
)


# 4. Definir os hiperparâmetros e opções de busca
param_grid = {
    "model__max_depth": [2, 5, 10, 15, 20, None],

    "model__min_samples_leaf": [1, 10, 20, 30, 50, 75, 100],

    "model__min_samples_split": [2, 10, 20, 40, 60, 80, 100],

    "model__criterion": ["gini", "entropy", "log_loss"]
}


# 5. Configurar o Grid Search
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    error_score="raise",
    verbose=1
)


# 6. Executar a otimização
print("\nExecutando Grid Search...")

grid_search.fit(X_treino, y_treino)


# 7. Recuperar os melhores hiperparâmetros
print("\nMelhores parâmetros encontrados pelo Grid Search:")
print(grid_search.best_params_)

print("\nMelhor AUC na validação:")
print(grid_search.best_score_)


# 8. Recuperar o melhor pipeline
final_pipeline = grid_search.best_estimator_


# 9. Avaliar o modelo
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

print("\nAUC no conjunto de teste:")
print(roc_auc_score(y_test, X_test_probability))


# 10. Preparar os dados para SHAP
clinical = final_pipeline.named_steps["clinical"]
scaler = final_pipeline.named_steps["scale"]

X_test_clinical = clinical.transform(X_test)
X_test_scaled = scaler.transform(X_test_clinical)


# 11. Aplicar SHAP na árvore treinada
explainer = shap.TreeExplainer(
    final_pipeline.named_steps["model"]
)

shap_values = explainer(X_test_scaled)


# Selecionar a classe positiva quando houver saída para duas classes
if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]


# 12. Gerar gráficos SHAP
shap.plots.bar(shap_values)

shap.plots.beeswarm(shap_values)

plt.show()
