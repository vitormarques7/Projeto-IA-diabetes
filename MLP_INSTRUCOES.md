# MLP — experimentos atualizados

Execute na raiz do projeto:

```bash
python -m pip install -r requirements-experimento.txt
python -m src.data.download
python -m src.models.modelo_mlp --particles 5 --iterations 4
```

O módulo reutiliza o `load_split` oficial (701/176, semente 0) e `build_pipeline` do grupo. A rede mantém a semente 42. Todos os ajustes, inclusive imputação e reamostragem, são refeitos dentro das dobras de validação. O teste não seleciona os modelos. O GridSearch e PSO usam AUC média de cinco dobras estratificadas, três cenários de reamostragem e a representação da idade escolhida por validação em cada cenário. O PSO utiliza inércia 0,7, coeficientes cognitivo e social 1,5, 5 partículas e 4 atualizações; explora arquitetura e ativação discretas, regularização e taxa de aprendizagem em escala logarítmica. SHAP explica a probabilidade da classe positiva do GridSearch e PSO no cenário escolhido por AUC CV, utilizando dados reais de treino como referência e teste como conjunto explicado. Os valores SHAP referem-se aos atributos transformados; se a representação for one-hot, as faixas aparecem separadamente.

Saídas em `results/mlp/`: resultados.csv, encoders.csv, balanceamento.csv, seleção, resultados individuais da grade, histórico do PSO, modelos e gráficos SHAP. O argumento `--quick --folds 2 --particles 2 --iterations 1` serve apenas para testes de funcionamento, não para os slides finais.

Execução real concluída com os dois arquivos verificados por SHA-256. Os resultados estão em results/mlp. A execução desta entrega utilizou as versões de bibliotecas registradas em requirements-experimento.txt; o requirements.txt original do grupo foi preservado. Para reproduzir com essas versões, use o arquivo de dependências do experimento. A seleção foi NONE + PSO pela AUC de validação cruzada (0,8722); SMOTE + PSO teve maior AUC e acurácia no teste, mas não foi selecionado pelo teste. F1 e recall são da classe positiva (Outcome=1).

O arquivo `src/models/modelo_mlp.py` substitui a versão anterior da branch `issue-3-MLP`. Antes de executar, sincronize a branch com a `main` para ter `src/models/knn_preparation.py`, que fornece os encoders compartilhados.
