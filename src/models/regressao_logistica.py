"""Regressão Logística: baseline, ajuste, reprodução do artigo e extras.

Arquivo único. Rode com:
    python src/models/regressao_logistica.py

MAPA: O QUE CADA PARTE FAZ
--------------------------
  Parte 1  -> baseline: regressão logística com parâmetros padrão (3 cenários)
  Parte 2  -> ajustada: GridSearchCV com Pipeline, sem vazamento de dados
  Parte 3  -> reprodução fiel ao artigo (lbfgs, 4 penalidades, cv=3, acurácia)
  Extras:
    1) Encoders      -> converte colunas de texto (categorias) em números
    2) SMOTE         -> cria pacientes sintéticos, SÓ se as classes forem desbalanceadas
    3) Otimização    -> acha os melhores hiperparâmetros (GridSearch e PSO)
    4) SHAP          -> mostra quais variáveis mais influenciam a previsão
    5) Ensemble      -> combina vários modelos em um só

ORDEM EM QUE O main() EXECUTA
-----------------------------
  Partes 1, 2 e 3 -> Extras (decide SMOTE -> encoder -> GridSearch -> PSO
  -> SHAP -> Ensemble -> tabela final)
"""
import warnings
from pathlib import Path

# numpy: contas com vetores e números aleatórios (PSO e SHAP) e marcar como
# "falha" (nan) as combinações que dão erro na Parte 3.
import numpy as np

# pandas: lê e manipula tabelas (os CSVs) em código.
import pandas as pd

# matplotlib: faz os gráficos. O "Agg" salva em arquivo, sem abrir janela,
# então funciona até em computador sem tela. (A linha matplotlib.use("Agg")
# precisa vir ANTES de importar o pyplot.)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# imblearn (imbalanced-learn): biblioteca para dados desbalanceados.
# SMOTE e ADASYN criam exemplos SINTÉTICOS da classe minoritária
# (pessoas com diabetes), para equilibrar o número de casos de cada classe.
from imblearn.over_sampling import ADASYN, SMOTE

# Pipeline do imblearn: encadeia etapas (reamostragem -> modelo).
# Precisa ser o do imblearn, porque o do sklearn não aceita etapas que
# alteram o número de linhas, como SMOTE e ADASYN.
from imblearn.pipeline import Pipeline

# clone: faz uma cópia "limpa" (sem treino) de um objeto do sklearn.
# Serve para cada fold começar do zero, sem sobra do fold anterior.
from sklearn.base import clone

# ColumnTransformer: aplica um tratamento diferente para cada grupo de colunas
# (numéricas de um jeito, categóricas de outro).
from sklearn.compose import ColumnTransformer

# Os modelos do ensemble:
#   RandomForest     = muitas árvores de decisão votando
#   GradientBoosting = árvores em sequência, cada uma corrige o erro da anterior
#   VotingClassifier = junta os modelos e tira a média das probabilidades
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)

# O modelo em si: regressão logística, pronta no scikit-learn.
from sklearn.linear_model import LogisticRegression

# Funções que calculam cada métrica de avaliação.
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# GridSearchCV: testa várias combinações de parâmetros com validação cruzada.
# StratifiedKFold: divide os dados em partes mantendo a proporção de
# diabéticos e não diabéticos em cada parte.
# cross_val_score: faz a validação cruzada e devolve a nota de cada parte.
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

# Pipeline do sklearn (renomeado para não confundir com o do imblearn).
# Aqui só serve para encadear "encoder -> escala" dentro das colunas categóricas.
from sklearn.pipeline import Pipeline as SkPipeline

# MinMaxScaler: coloca cada variável entre 0 e 1 (escala usada no artigo).
# OneHotEncoder e OrdinalEncoder: transformam categorias em números.
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

# TargetEncoder só existe no scikit-learn 1.3 ou mais novo. Se a versão for
# antiga, o import falha e o script segue sem esse encoder (não quebra).
try:
    from sklearn.preprocessing import TargetEncoder
except ImportError:
    TargetEncoder = None

# __file__ é o caminho deste arquivo (src/models/regressao_logistica.py).
# parents[2] sobe duas pastas (models -> src -> raiz do projeto), então o
# código funciona em qualquer computador, sem caminho fixo tipo C:\Users\...
RAIZ = Path(__file__).resolve().parents[2]

# Pasta com os dados já tratados: data/processed/
PASTA = RAIZ / "data" / "processed"

# Os 3 cenários de balanceamento. Cada um é uma subpasta com train.csv e test.csv:
#   none   = dados como estão (sem balancear)
#   smote  = classe minoritária ampliada com SMOTE
#   adasyn = classe minoritária ampliada com ADASYN
CENARIOS = ["none", "smote", "adasyn"]

# Nome da coluna que diz se a pessoa tem diabetes (0 = não, 1 = sim).
# É o que o modelo tenta prever.
COLUNA_ALVO = "Outcome"

# Parâmetros fixos usados no baseline (Parte 1).
# max_iter=1000: máximo de tentativas do algoritmo para ajustar o modelo.
# random_state=42: fixa o sorteio interno, para o resultado ser sempre o mesmo
PARAMETROS_BASE = {"max_iter": 1000, "random_state": 42}

def carregar(caminho):
    # Lê o CSV e transforma em uma tabela (DataFrame).
    df = pd.read_csv(caminho)
    # Devolve dois pedaços:
    #   X = todas as colunas EXCETO a alvo (glicose, IMC, idade, etc.)
    #   y = só a coluna alvo (a resposta correta que o modelo deve aprender)
    return df.drop(columns=[COLUNA_ALVO]), df[COLUNA_ALVO]

def metricas(y_real, previsoes, probabilidades):
    """Métricas ponderadas (average='weighted'), como parece ser no artigo."""
    # y_real         = resposta correta (0 ou 1)
    # previsoes      = o que o modelo respondeu (0 ou 1)
    # probabilidades = probabilidade de ter diabetes (de 0 a 1), usada no AUC
    #
    # average="weighted": calcula a métrica para cada classe e faz a média
    # ponderada pelo tamanho de cada uma (a classe maior pesa mais).
    return {
        # Precisão: dos que o modelo disse "tem diabetes", quantos realmente têm.
        "Precisão": precision_score(y_real, previsoes, average="weighted"),
        # Recall: dos que realmente têm diabetes, quantos o modelo encontrou.
        "Recall": recall_score(y_real, previsoes, average="weighted"),
        # F1: equilíbrio (média harmônica) entre precisão e recall.
        "F1": f1_score(y_real, previsoes, average="weighted"),
        # Acurácia: porcentagem de acertos no total.
        "Acurácia": accuracy_score(y_real, previsoes),
        # AUC: capacidade de separar quem tem de quem não tem diabetes
        # (1.0 = perfeito, 0.5 = chute). Usa probabilidades, não só 0/1.
        "AUC": roc_auc_score(y_real, probabilidades),
    }

def parte1_baseline():
    """Parâmetros fixos, treino e teste prontos de cada cenário."""
    # Lista onde cada cenário vai guardar uma linha de resultados.
    linhas = []
    for cenario in CENARIOS:
        # Carrega o treino e o teste JÁ PRONTOS daquele cenário.
        # Treino = dados para o modelo APRENDER.
        # Teste  = dados que ele nunca viu, para AVALIAR se aprendeu.
        X_tr, y_tr = carregar(PASTA / cenario / "train.csv")
        X_te, y_te = carregar(PASTA / cenario / "test.csv")

        # Cria o modelo com os parâmetros fixos (**) e treina com .fit().
#.fit() é o comando que treina o modelo. Antes dele, o LogisticRegression(...) só cria o modelo “vazio”,
#  com os pesos ainda sem valor útil. Ao chamar .fit(X_tr, y_tr), 
        modelo = LogisticRegression(**PARAMETROS_BASE).fit(X_tr, y_tr)

        # predict()       -> respostas 0/1
        # predict_proba() -> probabilidades; [:, 1] pega a da classe 1 (diabetes)
        m = metricas(y_te, modelo.predict(X_te), modelo.predict_proba(X_te)[:, 1])

        # Guarda o resultado: nome do cenário + todas as métricas.
        linhas.append({"Cenário": cenario, **m})

    # Transforma a lista em uma tabela.
    return pd.DataFrame(linhas)

def parte2_ajustada():
    """Busca de parâmetros por validação cruzada, só no treino.
    A reamostragem (SMOTE/ADASYN) fica DENTRO do pipeline, então em cada fold
    ela só vê o treino daquele fold. Por isso a busca parte de none/train.csv.
    """
    # Aqui os dois arquivos vêm sempre da pasta "none" (dados originais).
    # O balanceamento é feito DENTRO do Pipeline, e não nos arquivos prontos.
    X_tr, y_tr = carregar(PASTA / "none" / "train.csv")
    X_te, y_te = carregar(PASTA / "none" / "test.csv")

    # As 3 opções de reamostragem a comparar.
    # "passthrough" = não faz nada (equivale ao cenário "none").
    # random_state=0 fixa o sorteio para o resultado ser reproduzível.
    amostradores = {
        "none": "passthrough",
        "smote": SMOTE(random_state=0),
        "adasyn": ADASYN(random_state=0),
    }
    # Grade de parâmetros a testar. "modelo__" indica que pertencem à etapa
    # chamada "modelo" do Pipeline. Total: 5 x 2 x 2 = 20 combinações.
    grade = {
        # C: inverso da força de regularização. Pequeno = modelo mais
        # "contido"/simples; grande = modelo mais livre para se ajustar.
        "modelo__C": [0.01, 0.1, 1, 10, 100],
        # penalty: tipo de regularização, que evita ajustar demais ao treino.
        # l1 pode zerar coeficientes; l2 apenas os reduz.
        "modelo__penalty": ["l1", "l2"],
        # class_weight: None = trata as classes igualmente;
        # "balanced" = dá mais peso à classe com menos exemplos.
        "modelo__class_weight": [None, "balanced"],
    }
    # Validação cruzada: divide o TREINO em 5 partes (folds). Em cada rodada,
    # treina com 4 e valida na 5ª, até todas serem a validação uma vez.
    # shuffle=True embaralha antes de dividir; random_state=42 fixa o sorteio.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    linhas = []
    for cenario, amostrador in amostradores.items():
        # Pipeline = fila de 2 etapas:
        #   1) amostragem: balanceia os dados (ou não faz nada)
        #   2) modelo: regressão logística
        # solver="liblinear": algoritmo que suporta l1 e l2 (precisamos dos
        # dois) e funciona bem em dados pequenos. max_iter=5000 dá folga.
        pipe = Pipeline(
            [
                ("amostragem", amostrador),
                ("modelo", LogisticRegression(solver="liblinear", max_iter=5000)),
            ]
        )
        # GridSearchCV testa as 20 combinações da grade, cada uma em 5 folds
        # (100 treinos por cenário), e escolhe a de maior AUC.
        # scoring="roc_auc": o critério de escolha é o AUC.
        # n_jobs=1: roda um treino de cada vez (mais lento, porém mais estável).
        # Com n_jobs=-1 ele usaria todos os núcleos do processador.
        busca = GridSearchCV(pipe, grade, scoring="roc_auc", cv=cv, n_jobs=1)

        # Executa a busca usando SÓ o treino. O teste não é tocado aqui.
        busca.fit(X_tr, y_tr)

        # Melhor modelo encontrado, já retreinado com todo o treino.
        melhor = busca.best_estimator_

        # Só agora usa o teste, uma vez, para a avaliação final.
        m = metricas(y_te, melhor.predict(X_te), melhor.predict_proba(X_te)[:, 1])

        # Tira o prefixo "modelo__" dos nomes, só para mostrar de forma limpa.
        parametros = {k.replace("modelo__", ""): v for k, v in busca.best_params_.items()}

        # Guarda: cenário, métricas no teste, AUC médio da validação cruzada
        # (best_score_) e os melhores parâmetros achados.
        linhas.append(
            {"Cenário": cenario, **m, "AUC (CV)": busca.best_score_, "Parâmetros": parametros}
        )
    return pd.DataFrame(linhas)


def parte3_artigo():
    """Reprodução fiel à metodologia de Tasin et al. (2023).

    Diferenças em relação à Parte 2 (de propósito, para reproduzir o artigo):
      - o balanceamento já está feito nos arquivos train.csv de cada cenário,
        ou seja, ocorre ANTES da validação cruzada (sem Pipeline);
      - solver padrão (lbfgs), que só aceita l2 ou nenhuma penalidade;
      - penalidades: l1, l2, elasticnet e nenhuma;
      - GridSearchCV com cv=3 e nota por acurácia;
      - max_iter=10000 e MinMaxScaler.
    """
    # Grade do artigo: 4 penalidades x 6 valores de C = 24 combinações.
    # (Os valores de C são uma suposição: o slide só informa as 24 combinações.)
    # None = sem regularização. Com None, o C não tem efeito.
    grade = {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2", "elasticnet", None],
    }

    linhas = []
    for cenario in CENARIOS:
        # Aqui cada cenário usa o SEU treino (já balanceado) e o SEU teste.
        X_tr, y_tr = carregar(PASTA / cenario / "train.csv")
        X_te, y_te = carregar(PASTA / cenario / "test.csv")

        # Escala de 0 a 1. O mínimo e o máximo vêm só do treino; o teste
        # é transformado com a mesma régua. Se os CSVs já estiverem em
        # escala 0-1, o resultado praticamente não muda.
        escala = MinMaxScaler().fit(X_tr)
        X_tr = escala.transform(X_tr)
        X_te = escala.transform(X_te)

        # Solver padrão (lbfgs) de propósito: é o que o artigo usou.
        # error_score=np.nan: combinação que dá erro vira nan em vez de
        # interromper a busca. É o que acontece com l1 e elasticnet.
        busca = GridSearchCV(
            LogisticRegression(max_iter=10000),
            grade,
            scoring="accuracy",
            cv=3,
            error_score=np.nan,
            n_jobs=1,
        )
        # Silencia os avisos longos das combinações que falham; a contagem
        # das falhas é feita logo abaixo.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            busca.fit(X_tr, y_tr)

        # Combinações sem nota (nan) = combinações que falharam.
        total = len(busca.cv_results_["mean_test_score"])
        falhas = int(np.isnan(busca.cv_results_["mean_test_score"]).sum())

        melhor = busca.best_estimator_
        m = metricas(y_te, melhor.predict(X_te), melhor.predict_proba(X_te)[:, 1])

        linhas.append(
            {
                "Cenário": cenario,
                **m,
                "Acurácia (CV)": busca.best_score_,
                "Falhas": f"{falhas} de {total}",
                "Parâmetros": busca.best_params_,
            }
        )
    return pd.DataFrame(linhas)

# ----------------------------------------------------------------------
# Configurações
# ----------------------------------------------------------------------

# Se a classe minoritária for MENOR que essa fração do treino, aplica SMOTE.
# 0.40 = menos de 40% dos pacientes. Com 50% as classes estão equilibradas.
LIMITE_DESBALANCEAMENTO = 0.40

# Mesma validação cruzada da Parte 2, para a comparação ser justa.
# 5 partes; shuffle embaralha antes de dividir; random_state=42 fixa o sorteio.
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Pasta onde os gráficos do SHAP são salvos (criada se não existir).
PASTA_RELATORIOS = RAIZ / "reports"

# Grade da Parte 2 (5 x 2 x 2 = 20 combinações). "modelo__" = etapa "modelo"
# do Pipeline. Só o GridSearch usa; o PSO tem o seu próprio espaço de busca.
GRADE = {
    "modelo__C": [0.01, 0.1, 1, 10, 100],
    "modelo__penalty": ["l1", "l2"],
    "modelo__class_weight": [None, "balanced"],
}

# ----------------------------------------------------------------------
# 1) Encoders para dados categóricos
# ----------------------------------------------------------------------
# Modelos só entendem números. Cada encoder converte texto em número de um jeito:
#   onehot  = uma coluna 0/1 por categoria (não inventa ordem entre elas)
#   ordinal = um número por categoria (0, 1, 2...), assume uma ordem
#   target  = troca a categoria pela média do alvo naquela categoria
# handle_unknown: o que fazer com uma categoria que não apareceu no treino
# (ignora no onehot; vira -1 no ordinal), para o modelo não quebrar.
# sparse_output=False: devolve tabela comum em vez de matriz esparsa.
ENCODERS = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
# Só entra na lista se a versão do sklearn tiver o TargetEncoder.
if TargetEncoder is not None:
    ENCODERS["target"] = TargetEncoder(random_state=0)


def colunas_categoricas(X):
    """Colunas que não são numéricas (texto, categoria, booleano)."""
    # select_dtypes(exclude="number") pega tudo que NÃO é número.
    # No Pima + RTML todas as colunas são numéricas, então a lista vem vazia.
    return X.select_dtypes(exclude="number").columns.tolist()


def montar_preprocessamento(X, nome_encoder):
    """Numéricas -> MinMaxScaler. Categóricas -> encoder escolhido + MinMaxScaler.

    No dataset atual (Pima + RTML) todas as colunas são numéricas, então a parte
    categórica fica vazia e este passo só aplica a escala 0-1.
    """
    categoricas = colunas_categoricas(X)
    # Numéricas = todas as colunas que não são categóricas.
    numericas = [c for c in X.columns if c not in categoricas]

    # Cada tupla é (nome do grupo, o que aplicar, em quais colunas).
    etapas = [("num", MinMaxScaler(), numericas)]
    if categoricas:
        # Para categóricas: primeiro o encoder (texto -> número) e depois a
        # escala 0-1, para ficarem na mesma régua das numéricas.
        # clone() usa uma cópia nova do encoder, sem treino anterior.
        cat = SkPipeline(
            [("encoder", clone(ENCODERS[nome_encoder])), ("escala", MinMaxScaler())]
        )
        etapas.append(("cat", cat, categoricas))

    # verbose_feature_names_out=False mantém os nomes originais das colunas
    # (sem prefixo "num__"), o que deixa o gráfico do SHAP legível.
    return ColumnTransformer(etapas, verbose_feature_names_out=False)


# ----------------------------------------------------------------------
# 2) SMOTE somente se as classes forem desbalanceadas
# ----------------------------------------------------------------------
def escolher_amostrador(y):
    """Devolve SMOTE se a classe minoritária for rara; senão, não faz nada."""
    # value_counts(normalize=True) dá a fração de cada classe (ex.: 0.65 e 0.35);
    # min() pega a da classe minoritária.
    fracao = y.value_counts(normalize=True).min()
    if fracao < LIMITE_DESBALANCEAMENTO:
        print(f"Classe minoritária = {fracao:.1%} do treino -> desbalanceado: aplica SMOTE.")
        # random_state=0 fixa o sorteio, para o resultado ser reproduzível.
        return SMOTE(random_state=0)
    print(f"Classe minoritária = {fracao:.1%} do treino -> equilibrado: sem SMOTE.")
    # "passthrough" = etapa que não faz nada (os dados passam direto).
    return "passthrough"


def montar_pipeline(prep, amostrador, modelo):
    """prep -> amostragem -> modelo.

    O SMOTE vem DEPOIS da escala (ele usa distâncias entre pacientes) e fica
    dentro do Pipeline, então em cada fold só enxerga o treino daquele fold.
    """
    # Três etapas em fila. Os nomes importam: "modelo" é o prefixo usado na
    # grade (modelo__C) e "prep" é como o SHAP encontra o pré-processamento.
    return Pipeline(
        [
            ("prep", clone(prep)),
            # Se for SMOTE, clona; se for "passthrough" (texto), usa como está.
            ("amostragem", clone(amostrador) if amostrador != "passthrough" else amostrador),
            ("modelo", modelo),
        ]
    )


def regressao_logistica(parametros):
    """Regressão logística com os hiperparâmetros dados (solver que aceita l1 e l2)."""
    # liblinear: solver que aceita as penalidades l1 e l2 (o lbfgs não aceita l1).
    # max_iter=5000: máximo de tentativas do algoritmo para convergir.
    # **parametros: desempacota {"C": ..., "penalty": ..., "class_weight": ...}.
    return LogisticRegression(solver="liblinear", max_iter=5000, **parametros)


def escolher_encoder(X, y, amostrador):
    """Compara os encoders por AUC (validação cruzada). Sem categóricas, não se aplica."""
    # Sem colunas de texto não há o que codificar: devolve um nome qualquer
    # (não é usado) e avisa.
    if not colunas_categoricas(X):
        print("Nenhuma coluna categórica: os encoders não se aplicam a estes dados.")
        return "onehot"

    notas = {}
    for nome in ENCODERS:
        # Monta um pipeline completo com aquele encoder e uma regressão logística
        # padrão ({} = parâmetros padrão), só para comparar os encoders.
        pipe = montar_pipeline(
            montar_preprocessamento(X, nome), amostrador, regressao_logistica({})
        )
        # AUC médio nos 5 folds.
        notas[nome] = cross_val_score(pipe, X, y, scoring="roc_auc", cv=CV).mean()
    print("AUC (CV) por encoder:", {k: round(v, 4) for k, v in notas.items()})
    # max com key=notas.get devolve o NOME do encoder de maior AUC.
    melhor = max(notas, key=notas.get)
    print(f"Encoder escolhido: {melhor}")
    return melhor


# ----------------------------------------------------------------------
# 3) Otimização: GridSearch e PSO
# ----------------------------------------------------------------------
def otimizar_grid(X_tr, y_tr, prep, amostrador):
    """GridSearch: testa as 20 combinações da grade, uma por uma."""
    # Modelo "vazio": os parâmetros reais vêm da grade.
    pipe = montar_pipeline(prep, amostrador, regressao_logistica({}))
    # scoring="roc_auc": escolhe a combinação de maior AUC.
    # n_jobs=1: um treino de cada vez (mais lento, porém mais estável).
    busca = GridSearchCV(pipe, GRADE, scoring="roc_auc", cv=CV, n_jobs=1)
    # Usa SÓ o treino. O teste não é tocado aqui.
    busca.fit(X_tr, y_tr)
    # Tira o prefixo "modelo__" dos nomes, para virar {"C": ..., "penalty": ...}.
    parametros = {k.replace("modelo__", ""): v for k, v in busca.best_params_.items()}
    # Devolve: melhores parâmetros, AUC (CV) deles e quantas combinações testou.
    return parametros, busca.best_score_, len(busca.cv_results_["params"])


# Espaço de busca do PSO (contínuo):
#   posição 0 = log10(C), entre 10^-3 e 10^3 (a grade só chega a 0,01 ... 100)
#   posição 1 = tipo de penalidade: abaixo de 0,5 -> l1, senão l2
#   posição 2 = class_weight:       abaixo de 0,5 -> None, senão "balanced"
# Cada linha é [mínimo, máximo] de uma posição. O PSO só sabe mexer com números
# contínuos, por isso as escolhas "l1/l2" e "None/balanced" viram um número de
# 0 a 1 cortado em 0,5.
LIMITES_PSO = np.array([[-3.0, 3.0], [0.0, 1.0], [0.0, 1.0]])


def decodificar(particula):
    """Transforma a posição (números contínuos) em hiperparâmetros de verdade."""
    return {
        # 10 elevado ao primeiro número: -3 -> 0,001 ... 0 -> 1 ... 3 -> 1000.
        # Escala logarítmica porque o que importa é a ordem de grandeza do C.
        "C": float(10 ** particula[0]),
        "penalty": "l1" if particula[1] < 0.5 else "l2",
        "class_weight": None if particula[2] < 0.5 else "balanced",
    }


def pso(objetivo, limites, n_particulas=12, n_iteracoes=15, semente=42):
    """Otimização por Enxame de Partículas (PSO), maximizando `objetivo`.

    Cada partícula é um candidato de hiperparâmetros. Em cada iteração ela se
    move combinando três tendências:
      - inércia (w): continuar na direção em que já ia;
      - memória (c1): voltar para o melhor ponto que ELA já visitou;
      - enxame (c2): ir em direção ao melhor ponto que o ENXAME inteiro achou.
    """
    # w, c1, c2: o peso de cada tendência (valores clássicos do PSO).
    w, c1, c2 = 0.7, 1.5, 1.5
    # Gerador de números aleatórios com semente fixa: resultado reproduzível.
    rng = np.random.default_rng(semente)
    baixo, alto = limites[:, 0], limites[:, 1]
    d = len(limites)  # número de dimensões (3: C, penalidade, class_weight)

    # Posição inicial de cada partícula: sorteada em qualquer ponto do espaço.
    pos = rng.uniform(baixo, alto, size=(n_particulas, d))
    # Velocidade inicial pequena (10% da largura do espaço).
    vel = rng.uniform(-(alto - baixo), alto - baixo, size=(n_particulas, d)) * 0.1

    # "Memória" de cada partícula: o melhor lugar que ela já visitou e a nota dele.
    melhor_pos = pos.copy()
    melhor_val = np.array([objetivo(p) for p in pos])  # avalia as 12 iniciais
    avaliacoes = n_particulas

    # Melhor ponto do ENXAME inteiro até agora.
    g = melhor_val.argmax()
    global_pos, global_val = melhor_pos[g].copy(), melhor_val[g]
    historico = [global_val]  # guarda a melhor nota a cada iteração

    for _ in range(n_iteracoes):
        # Números aleatórios que dão "sorte" ao puxão da memória e do enxame.
        r1 = rng.random((n_particulas, d))
        r2 = rng.random((n_particulas, d))
        # Nova velocidade = inércia + puxão para o meu melhor + puxão para o melhor do enxame.
        vel = w * vel + c1 * r1 * (melhor_pos - pos) + c2 * r2 * (global_pos - pos)
        # Anda e não deixa sair do espaço de busca (clip corta nos limites).
        pos = np.clip(pos + vel, baixo, alto)

        # Avalia as novas posições (aqui é onde gasta tempo: cada uma roda a
        # validação cruzada inteira).
        val = np.array([objetivo(p) for p in pos])
        avaliacoes += n_particulas

        # Atualiza a memória das partículas que melhoraram.
        melhorou = val > melhor_val
        melhor_pos[melhorou] = pos[melhorou]
        melhor_val[melhorou] = val[melhorou]

        # Atualiza o melhor do enxame, se alguém superou o recorde.
        g = melhor_val.argmax()
        if melhor_val[g] > global_val:
            global_pos, global_val = melhor_pos[g].copy(), melhor_val[g]
        historico.append(global_val)

    return global_pos, global_val, historico, avaliacoes


def otimizar_pso(X_tr, y_tr, prep, amostrador):
    """Usa o PSO para achar os hiperparâmetros, com o mesmo AUC (CV) do GridSearch."""

    def objetivo(particula):
        # A "nota" de uma partícula: monta o modelo com os hiperparâmetros dela
        # e mede o AUC médio na validação cruzada (só no treino).
        pipe = montar_pipeline(
            prep, amostrador, regressao_logistica(decodificar(particula))
        )
        return cross_val_score(pipe, X_tr, y_tr, scoring="roc_auc", cv=CV).mean()

    melhor, nota, historico, avaliacoes = pso(objetivo, LIMITES_PSO)
    # decodificar() converte a melhor posição em hiperparâmetros legíveis.
    return decodificar(melhor), nota, avaliacoes, historico


# ----------------------------------------------------------------------
# 4) SHAP: quanto cada variável empurra a previsão
# ----------------------------------------------------------------------
def explicar_shap(pipe, X_tr, X_te):
    """Calcula e salva a importância das variáveis (SHAP) do modelo final."""
    # Pega de dentro do pipeline já treinado: o pré-processamento e o modelo.
    prep = pipe.named_steps["prep"]
    lr = pipe.named_steps["modelo"]
    # Nomes das colunas depois do pré-processamento (para o gráfico).
    nomes = list(prep.get_feature_names_out())
    # O SHAP explica o modelo, que enxerga os dados JÁ transformados (escala 0-1).
    Xt_tr = prep.transform(X_tr)
    Xt_te = prep.transform(X_te)

    try:
        import shap

        # LinearExplainer: o SHAP específico para modelos lineares.
        # Xt_tr é o "fundo": o que o SHAP considera como o paciente médio.
        explicador = shap.LinearExplainer(lr, Xt_tr)
        valores = explicador.shap_values(Xt_te)
        # Versões diferentes do shap devolvem formatos diferentes; aqui tudo
        # é ajustado para uma tabela (paciente x variável) da classe "tem diabetes".
        if isinstance(valores, list):
            valores = valores[1]
        valores = np.asarray(valores)
        if valores.ndim == 3:
            valores = valores[:, :, 1]
        metodo = "shap.LinearExplainer"
    except ImportError:
        # Biblioteca não instalada. Para modelo linear com variáveis independentes,
        # o SHAP tem fórmula exata: peso x (valor do paciente - média do treino).
        # Positivo = empurra para "tem diabetes"; negativo = empurra para "não tem".
        valores = (Xt_te - Xt_tr.mean(axis=0)) * lr.coef_[0]
        metodo = "fórmula linear exata (biblioteca shap não instalada)"
        shap = None

    # Importância global de cada variável = média do valor ABSOLUTO do SHAP
    # (o sinal não importa aqui, só o tamanho do impacto), da maior para a menor.
    importancia = (
        pd.DataFrame({"Variável": nomes, "Importância (|SHAP| médio)": np.abs(valores).mean(axis=0)})
        .sort_values("Importância (|SHAP| médio)", ascending=False)
        .reset_index(drop=True)
    )

    # Cria a pasta reports/ se ainda não existir.
    PASTA_RELATORIOS.mkdir(exist_ok=True)

    # Gráfico de barras: quais variáveis mais pesam, em média.
    # iloc[::-1] inverte a ordem, porque o gráfico horizontal desenha de baixo para cima.
    ordem = importancia.iloc[::-1]
    plt.figure(figsize=(7, 4.5))
    plt.barh(ordem["Variável"], ordem["Importância (|SHAP| médio)"], color="#1f6fb5")
    plt.xlabel("|SHAP| médio (impacto na previsão, em log-odds)")
    plt.title("Importância das variáveis (SHAP)")
    plt.tight_layout()
    plt.savefig(PASTA_RELATORIOS / "shap_importancia.png", dpi=150)
    plt.close()

    # Gráfico de pontos: além do tamanho, mostra a DIREÇÃO do efeito (cada ponto
    # é um paciente; a cor é o valor da variável). Só existe com a biblioteca shap.
    if shap is not None:
        shap.summary_plot(valores, Xt_te, feature_names=nomes, show=False)
        plt.tight_layout()
        plt.savefig(PASTA_RELATORIOS / "shap_resumo.png", dpi=150)
        plt.close()

    return importancia, metodo


# ----------------------------------------------------------------------
# 5) Extra: Ensemble
# ----------------------------------------------------------------------
def montar_ensemble(parametros_lr):
    """Voto suave: a previsão final é a MÉDIA das probabilidades dos 3 modelos.

    Combina um modelo linear (a regressão logística já ajustada) com dois modelos
    de árvores, que capturam relações não lineares que a logística não pega.
    """
    return VotingClassifier(
        estimators=[
            # A regressão logística com os melhores parâmetros achados na otimização.
            ("lr", regressao_logistica(parametros_lr)),
            # 300 árvores independentes que votam.
            ("rf", RandomForestClassifier(n_estimators=300, random_state=42)),
            # Árvores em sequência, cada uma corrigindo os erros da anterior.
            ("gb", GradientBoostingClassifier(random_state=42)),
        ],
        # "soft" = média das PROBABILIDADES (o "hard" contaria votos de 0/1).
        voting="soft",
    )


# ----------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------
def avaliar(nome, pipe, X_tr, y_tr, X_te, y_te):
    """Treina no treino, avalia no teste e calcula o AUC por validação cruzada."""
    # AUC (CV): nota média da validação cruzada, só com dados de treino.
    nota_cv = cross_val_score(pipe, X_tr, y_tr, scoring="roc_auc", cv=CV).mean()
    # Treina com TODO o treino e avalia uma única vez no teste (dados nunca vistos).
    pipe.fit(X_tr, y_tr)
    m = metricas(y_te, pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1])
    return {"Modelo": nome, **m, "AUC (CV)": nota_cv}

# ----------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------
def executar_partes_1_a_3():
    """Roda e imprime as Partes 1, 2 e 3."""
    # Função que formata números com 4 casas decimais (ex.: 0.7448).
    formato = lambda v: f"{v:.4f}"

    print("Modelo: Regressão Logística")

    # Executa e mostra a Parte 1 (baseline, parâmetros fixos).
    print(f"\n=== Parte 1: baseline {PARAMETROS_BASE} ===")
    print(parte1_baseline().to_string(index=False, float_format=formato))

    # Guarda o resultado da Parte 2 em uma variável, porque vamos usá-lo
    # duas vezes: para a tabela e para a lista de parâmetros.
    resultado = parte2_ajustada()

    # Mostra a tabela SEM a coluna "Parâmetros", que é larga e quebrava a linha no terminal.
    print("\n=== Parte 2: parâmetros ajustados por validação cruzada ===")
    print(
        resultado.drop(columns=["Parâmetros"]).to_string(
            index=False, float_format=formato
        )
    )

    # Mostra os melhores parâmetros de cada cenário em linhas separadas.
    # iterrows() percorre a tabela linha por linha; o "_" ignora o índice.
    # {...:<7} alinha o nome do cenário à esquerda, em 7 caracteres.
    print("\nMelhores parâmetros por cenário:")
    for _, linha in resultado.iterrows():
        print(f"  {linha['Cenário']:<7} {linha['Parâmetros']}")

    # Parte 3: mesma metodologia do artigo (lbfgs, 4 penalidades, cv=3).
    artigo = parte3_artigo()

    print("\n=== Parte 3: metodologia do artigo (lbfgs, cv=3, acurácia) ===")
    print(
        artigo.drop(columns=["Parâmetros"]).to_string(
            index=False, float_format=formato
        )
    )

    print("\nMelhores parâmetros por cenário (artigo):")
    for _, linha in artigo.iterrows():
        print(f"  {linha['Cenário']:<7} {linha['Parâmetros']}")

def executar_extras():
    """Roda os extras: SMOTE condicional, encoders, GridSearch x PSO, SHAP e ensemble."""
    # Formata números com 4 casas decimais nas tabelas (ex.: 0.7448).
    formato = lambda v: f"{v:.4f}"

    # Os dados originais (sem balancear): o balanceamento é feito no Pipeline,
    # por isso aqui lê sempre a pasta "none".
    X_tr, y_tr = carregar(PASTA / "none" / "train.csv")
    X_te, y_te = carregar(PASTA / "none" / "test.csv")

    # --- Preparação: decide SMOTE, encoder e pré-processamento ---
    print("=== Preparação ===")
    amostrador = escolher_amostrador(y_tr)
    encoder = escolher_encoder(X_tr, y_tr, amostrador)
    prep = montar_preprocessamento(X_tr, encoder)

    # --- Otimização: roda os dois métodos e compara ---
    print("\n=== Otimização: GridSearch x PSO ===")
    p_grid, nota_grid, n_grid = otimizar_grid(X_tr, y_tr, prep, amostrador)
    print(f"GridSearch: {n_grid} combinações | AUC (CV) = {nota_grid:.4f} | {p_grid}")

    p_pso, nota_pso, n_pso, historico = otimizar_pso(X_tr, y_tr, prep, amostrador)
    print(f"PSO:        {n_pso} avaliações  | AUC (CV) = {nota_pso:.4f} | {p_pso}")
    # Mostra o quanto o PSO melhorou da primeira à última iteração.
    print(f"PSO, melhor AUC (CV) por iteração: início {historico[0]:.4f} -> fim {historico[-1]:.4f}")

    # Treina e avalia a regressão logística com os parâmetros de cada método.
    resultados = [
        avaliar("Reg. Logística (GridSearch)", montar_pipeline(prep, amostrador, regressao_logistica(p_grid)), X_tr, y_tr, X_te, y_te),
        avaliar("Reg. Logística (PSO)", montar_pipeline(prep, amostrador, regressao_logistica(p_pso)), X_tr, y_tr, X_te, y_te),
    ]

    # O melhor otimizador é escolhido pela AUC de VALIDAÇÃO CRUZADA (treino),
    # nunca pelo teste, para o teste continuar sendo uma avaliação honesta.
    if nota_pso > nota_grid:
        escolhido, parametros_finais = "PSO", p_pso
    else:
        escolhido, parametros_finais = "GridSearch", p_grid
    print(f"Otimizador com melhor AUC (CV): {escolhido}")

    # --- SHAP: explica o modelo final (a logística com os melhores parâmetros) ---
    print("\n=== SHAP (modelo final: regressão logística) ===")
    pipe_final = montar_pipeline(prep, amostrador, regressao_logistica(parametros_finais)).fit(X_tr, y_tr)
    importancia, metodo = explicar_shap(pipe_final, X_tr, X_te)
    print(f"Método: {metodo}")
    print(importancia.to_string(index=False, float_format=formato))
    print(f"Gráficos salvos em: {PASTA_RELATORIOS}")

    # --- Ensemble: junta logística + Random Forest + Gradient Boosting ---
    print("\n=== Ensemble (voto suave: logística + Random Forest + Gradient Boosting) ===")
    resultados.append(
        avaliar("Ensemble (LR + RF + GB)", montar_pipeline(prep, amostrador, montar_ensemble(parametros_finais)), X_tr, y_tr, X_te, y_te)
    )

    # --- Tabela final: todos os modelos lado a lado, no mesmo conjunto de teste ---
    print("\n=== Comparação final (conjunto de teste) ===")
    print(pd.DataFrame(resultados).to_string(index=False, float_format=formato))

def main():
    # Avisos de obsolescência do scikit-learn (ex.: 'penalty') só poluem a saída.
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    # Versões novas avisam (UserWarning) que 'penalty' será substituído por
    # 'l1_ratio'. O parâmetro continua funcionando, igual ao artigo e à Parte 2.
    warnings.filterwarnings("ignore", message=".*penalty.*")

    # Primeiro as Partes 1, 2 e 3; depois os extras.
    executar_partes_1_a_3()
    print("\n" + "=" * 70)
    print("EXTRAS: SMOTE condicional, encoders, PSO, SHAP e ensemble")
    print("=" * 70 + "\n")
    executar_extras()


# Só executa main() quando o arquivo é rodado diretamente
# (python src/models/regressao_logistica.py). Se outro arquivo importar este,
# nada roda sozinho.
if __name__ == "__main__":
    main()