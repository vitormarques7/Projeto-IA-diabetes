# MLP — segunda etapa (NONE e SMOTE)

## Objetivo

Avaliar o MLP sem balanceamento (NONE) e com SMOTE, comparando a linha de base (baseline) com a otimização de hiperparâmetros por GridSearchCV e Particle Swarm Optimization (PSO). Utilizar SHAP para interpretar as previsões.

Não são necessários encoders: as sete características clínicas são numéricas, a idade permanece em anos e a variável alvo `Outcome` já está representada por 0 (sem diabetes) e 1 (com diabetes).

## Execução

Na raiz do repositório, com Python 3.13 (versão utilizada nos experimentos):

```bash
python -m pip install -r requirements-experimento.txt
python -m src.data.download
python -m src.models.modelo_mlp
```

Se as bases originais já estiverem em `data/raw/`, com os nomes `pima.csv` e `rtml_without_insulin.xlsx` e os checksums do manifesto `data/sources.json`, o download pode ser omitido. O arquivo `requirements.txt` compartilhado do grupo não precisa ser alterado.

## Protocolo experimental

- Base combinada: 877 registros; divisão estratificada oficial de 701 para treino e 176 para teste, com semente 0.
- Pipeline compartilhado: tratamento de valores ausentes e insulina, reamostragem somente durante `fit`, normalização Min-Max e MLP. As transformações aprendidas são ajustadas dentro de cada dobra de validação.
- NONE: 468 registros negativos e 233 positivos no treino. SMOTE: 468 negativos e 468 positivos após a reamostragem do treino completo.
- Baseline: `MLPClassifier(max_iter=1000, random_state=42)`, demais parâmetros padrão.
- GridSearch: 32 combinações por cenário, com arquitetura, ativação, regularização L2 (`alpha`) e taxa inicial de aprendizagem.
- PSO: 5 partículas, 4 atualizações, inércia 0,7 e coeficientes cognitivo/social de 1,5; semente 42. As arquiteturas e ativações são discretas; `alpha` e taxa inicial de aprendizagem são explorados em escala logarítmica.
- Seleção: AUC média em validação cruzada estratificada de 5 dobras, com semente 0. O conjunto de teste não participa da escolha.
- Avaliação: acurácia, ROC-AUC, precisão, recall, F1 e matriz de confusão. Precisão, recall e F1 referem-se à classe positiva.
- SHAP: Permutation SHAP explica a probabilidade prevista da classe positiva para GridSearch e PSO no cenário selecionado por CV. A referência consiste em 40 registros reais de treino; os 176 registros de teste são explicados após o treinamento.

## Arquivos de saída

A pasta `results/mlp/` recebe `resultados.csv`, `balanceamento.csv`, `selecao.json`, resultados da grade, históricos de convergência do PSO, modelos treinados e gráficos e tabelas SHAP. Para evitar misturar saídas antigas e novas, use uma pasta de resultados diferente com `--results-dir` ou mova as saídas antigas antes de executar.

`--quick --folds 2 --particles 2 --iterations 1` é apenas um teste rápido de funcionamento; não reproduz os resultados da apresentação.

## Atualização da branch

Substitua `src/models/modelo_mlp.py` e este documento na branch `issue-3-MLP`. Mantenha `requirements-experimento.txt` e o pré-processamento comum da equipe. O MLP não depende mais do módulo de representação de idade do KNN. Não é necessário alterar o código dos demais modelos nem os arquivos de dados.
