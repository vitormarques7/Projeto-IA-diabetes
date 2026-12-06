"""Regressão Logística: baseline, ajuste, reprodução do artigo e extras.

Arquivo único. Rode na raiz do projeto, com o ambiente ativo:
    python -m src.models.regressao_logistica
(também funciona com: python src/models/regressao_logistica.py)

Antes, gere os dados:
    python -m src.data.download
    python -m src.preprocessing.prepare

MAPA: O QUE CADA PARTE FAZ
--------------------------
  Parte 1  -> baseline: regressão logística com parâmetros fixos, nos CSVs
              já prontos (treino direto, sem validação cruzada)
  Parte 2  -> ajustada: GridSearchCV sobre os DADOS BRUTOS de load_split(),
              com build_pipeline(). Imputação, regressão de insulina,
              reamostragem e escala são reajustadas em cada fold.
  Parte 3  -> reprodução do artigo (lbfgs, 4 penalidades, cv=3, acurácia).
              Serve SÓ para reproduzir o artigo, não para escolher modelo.
  Extras: SMOTE condicional, encoders, GridSearch x PSO, SHAP e ensemble,
          todos também sobre os dados brutos + build_pipeline().
"""
import json
import sys
import warnings
from pathlib import Path

# __file__ é este arquivo (src/models/regressao_logistica.py); parents[2] sobe
# até a raiz do projeto. A raiz entra no sys.path para que "from src..." funcione
# mesmo quando o arquivo é rodado direto.
RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import numpy as np
import pandas as pd

# "Agg" salva gráficos em arquivo, sem abrir janela (vem ANTES do pyplot).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

try:
    from sklearn.preprocessing import TargetEncoder  # scikit-learn >= 1.3
except ImportError:
    TargetEncoder = None

# Pré-processamento compartilhado do projeto (README):
#   load_split()     -> dados BRUTOS de treino/teste (80/20 estratificado, semente 0)
#   build_pipeline() -> imputação + regressão de insulina + reamostragem + escala
#                       + modelo, tudo reajustado dentro de cada fold
from src.data import load_split
from src.preprocessing import build_pipeline

# ----------------------------------------------------------------------
# Configurações
# ----------------------------------------------------------------------
PASTA = RAIZ / "data" / "processed"          # CSVs já transformados (Parte 1 e 3)
PASTA_FIGURAS = RAIZ / "results" / "figures"  # gráficos (estrutura do README)
PASTA_METRICAS = RAIZ / "results" / "metrics"  # métricas e hiperparâmetros

# Cenários de reamostragem aceitos por build_pipeline(sampling=...).
CENARIOS = ["none", "smote", "adasyn"]

COLUNA_ALVO = "Outcome"
PARAMETROS_BASE = {"max_iter": 1000, "random_state": 42}

# As 7 características do modelo, na ordem do README.
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "Age"]

# Se a classe minoritária for menor que essa fração do treino, aplica SMOTE.
LIMITE_DESBALANCEAMENTO = 0.40

# Mesma validação cruzada em todo o arquivo (semente 0, como no README).
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

# Quantos treinos em paralelo. Cada fold refaz a imputação (XGB/SVR/GPR),
# então é lento: aumente (ex.: -1) se o computador aguentar.
N_JOBS = 1

# Grade (5 x 2 x 2 = 20 combinações). "model__" = etapa final do build_pipeline.
GRADE = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__penalty": ["l1", "l2"],
    "model__class_weight": [None, "balanced"],
}

# PSO: 8 partículas x (1 avaliação inicial + 8 iterações) = 72 avaliações.
# Cada avaliação = validação cruzada completa, por isso o enxame é pequeno.
N_PARTICULAS = 8
N_ITERACOES = 8


# ----------------------------------------------------------------------
# Funções de apoio
# ----------------------------------------------------------------------
def carregar(caminho):
    """Lê um CSV já processado e separa X (características) de y (Outcome)."""
    df = pd.read_csv(caminho)
    return df.drop(columns=[COLUNA_ALVO]), df[COLUNA_ALVO]


def metricas(y_real, previsoes, probabilidades):
    """Métricas ponderadas (average='weighted'), como parece ser no artigo."""
    return {
        "Precisão": precision_score(y_real, previsoes, average="weighted"),
        "Recall": recall_score(y_real, previsoes, average="weighted"),
        "F1": f1_score(y_real, previsoes, average="weighted"),
        "Acurácia": accuracy_score(y_real, previsoes),
        "AUC": roc_auc_score(y_real, probabilidades),
    }


def regressao_logistica(parametros):
    """Regressão logística com os hiperparâmetros dados.

    liblinear aceita l1 e l2 (o lbfgs não aceita l1).
    """
    return LogisticRegression(solver="liblinear", max_iter=5000, **parametros)


def sem_prefixo(parametros):
    """{'model__C': 1} -> {'C': 1}, só para mostrar e reutilizar."""
    return {k.replace("model__", ""): v for k, v in parametros.items()}


def salvar_json(nome, objeto):
    """Guarda hiperparâmetros e métricas em results/metrics/ (para o PR)."""
    PASTA_METRICAS.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)

    caminho = PASTA_METRICAS / nome
    caminho.write_text(json.dumps(objeto, indent=2, ensure_ascii=False, default=conv), encoding="utf-8")
    return caminho


# ----------------------------------------------------------------------
# Parte 1: baseline (CSVs prontos, parâmetros fixos, sem validação cruzada)
# ----------------------------------------------------------------------
def parte1_baseline():
    """Treino direto com parâmetros predefinidos: pode usar os CSVs prontos."""
    linhas = []
    for cenario in CENARIOS:
        X_tr, y_tr = carregar(PASTA / cenario / "train.csv")
        X_te, y_te = carregar(PASTA / cenario / "test.csv")
        modelo = LogisticRegression(**PARAMETROS_BASE).fit(X_tr, y_tr)
        m = metricas(y_te, modelo.predict(X_te), modelo.predict_proba(X_te)[:, 1])
        linhas.append({"Cenário": cenario, **m})
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------
# Parte 2: ajuste por validação cruzada, SEM vazamento
# ----------------------------------------------------------------------
def parte2_ajustada(split):
    """GridSearchCV sobre os dados BRUTOS, com build_pipeline() em cada cenário.

    Em cada fold, imputação, regressão de insulina, reamostragem (SMOTE/ADASYN)
    e escala são ajustadas só com os pacientes de treino daquele fold. O teste
    é usado uma única vez, no final, com os hiperparâmetros já escolhidos.
    """
    linhas = []
    for cenario in CENARIOS:
        pipe = build_pipeline(regressao_logistica({}), sampling=cenario)
        busca = GridSearchCV(
            pipe, GRADE, scoring="roc_auc", cv=CV, n_jobs=N_JOBS, error_score="raise"
        )
        busca.fit(split.X_train, split.y_train)  # só o treino

        melhor = busca.best_estimator_
        m = metricas(
            split.y_test,
            melhor.predict(split.X_test),
            melhor.predict_proba(split.X_test)[:, 1],
        )
        linhas.append(
            {
                "Cenário": cenario,
                **m,
                "AUC (CV)": busca.best_score_,
                "Parâmetros": sem_prefixo(busca.best_params_),
            }
        )
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------
# Parte 3: reprodução do artigo (Tasin et al., 2023)
# ----------------------------------------------------------------------
# Nesta parte o balanceamento já está feito nos CSVs, ANTES da validação
# cruzada: como no artigo. Por isso, com SMOTE/ADASYN, os folds de validação
# contêm exemplos sintéticos e a nota de CV fica otimista. A Parte 3 serve só
# para reproduzir o artigo; a escolha de modelo é feita nas Partes 2 e extras.
NOTA_VALIDACAO = {
    "none": "sem sintéticos",
    "smote": "CV inclui sintéticos (SMOTE)",
    "adasyn": "CV inclui sintéticos (ADASYN)",
}


def parte3_artigo():
    """Reprodução fiel à metodologia do artigo (lbfgs, 4 penalidades, cv=3)."""
    # 4 penalidades x 6 valores de C = 24 combinações. (Os valores de C são
    # uma suposição: o artigo só informa as 24 combinações.)
    grade = {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2", "elasticnet", None],
    }
    linhas = []
    for cenario in CENARIOS:
        X_tr, y_tr = carregar(PASTA / cenario / "train.csv")
        X_te, y_te = carregar(PASTA / cenario / "test.csv")

        escala = MinMaxScaler().fit(X_tr)
        X_tr = escala.transform(X_tr)
        X_te = escala.transform(X_te)

        # lbfgs (padrão) de propósito: é o que o artigo usou. Combinações com
        # l1 e elasticnet falham e viram nan (error_score).
        busca = GridSearchCV(
            LogisticRegression(max_iter=10000),
            grade,
            scoring="accuracy",
            cv=3,
            error_score=np.nan,
            n_jobs=1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            busca.fit(X_tr, y_tr)

        notas = busca.cv_results_["mean_test_score"]
        melhor = busca.best_estimator_
        m = metricas(y_te, melhor.predict(X_te), melhor.predict_proba(X_te)[:, 1])
        linhas.append(
            {
                "Cenário": cenario,
                **m,
                "Acurácia (CV)": busca.best_score_,
                "Falhas": f"{int(np.isnan(notas).sum())} de {len(notas)}",
                "Validação": NOTA_VALIDACAO[cenario],
                "Parâmetros": busca.best_params_,
            }
        )
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------
# Extra 1: encoders para dados categóricos
# ----------------------------------------------------------------------
#   onehot  = uma coluna 0/1 por categoria
#   ordinal = um número por categoria (assume ordem)
#   target  = troca a categoria pela média do alvo naquela categoria
ENCODERS = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
if TargetEncoder is not None:
    ENCODERS["target"] = TargetEncoder(random_state=0)


def colunas_categoricas(X):
    """Colunas que não são numéricas (texto, categoria, booleano)."""
    return X.select_dtypes(exclude="number").columns.tolist()


def montar_preprocessamento_categorico(X, nome_encoder):
    """Numéricas -> MinMaxScaler. Categóricas -> encoder escolhido + MinMaxScaler."""
    categoricas = colunas_categoricas(X)
    numericas = [c for c in X.columns if c not in categoricas]
    etapas = [("num", MinMaxScaler(), numericas)]
    if categoricas:
        cat = Pipeline([("encoder", clone(ENCODERS[nome_encoder])), ("escala", MinMaxScaler())])
        etapas.append(("cat", cat, categoricas))
    return ColumnTransformer(etapas, verbose_feature_names_out=False)


def escolher_encoder(X, y):
    """Compara os encoders por AUC (CV). Sem colunas categóricas, não se aplica.

    X são as 7 características do modelo. Este passo só decide o encoder; como
    os dados atuais são todos numéricos, ele não altera nada no modelo.
    """
    if not colunas_categoricas(X):
        print("Nenhuma coluna categórica: os encoders não se aplicam a estes dados.")
        return None
    notas = {}
    for nome in ENCODERS:
        pipe = Pipeline(
            [("prep", montar_preprocessamento_categorico(X, nome)), ("model", regressao_logistica({}))]
        )
        notas[nome] = cross_val_score(pipe, X, y, scoring="roc_auc", cv=CV).mean()
    print("AUC (CV) por encoder:", {k: round(v, 4) for k, v in notas.items()})
    melhor = max(notas, key=notas.get)
    print(f"Encoder escolhido: {melhor}")
    return melhor


# ----------------------------------------------------------------------
# Extra 2: SMOTE somente se as classes forem desbalanceadas
# ----------------------------------------------------------------------
def escolher_amostragem(y):
    """Devolve 'smote' se a classe minoritária for rara; senão, 'none'.

    O texto devolvido vai direto em build_pipeline(sampling=...): a reamostragem
    acontece dentro do pipeline e só vê o treino de cada fold.
    """
    fracao = y.value_counts(normalize=True).min()
    if fracao < LIMITE_DESBALANCEAMENTO:
        print(f"Classe minoritária = {fracao:.1%} do treino -> desbalanceado: aplica SMOTE.")
        return "smote"
    print(f"Classe minoritária = {fracao:.1%} do treino -> equilibrado: sem SMOTE.")
    return "none"


# ----------------------------------------------------------------------
# Extra 3: otimização (GridSearch e PSO), ambos com o mesmo AUC (CV)
# ----------------------------------------------------------------------
def otimizar_grid(split, sampling):
    """GridSearch: testa as 20 combinações, uma por uma."""
    pipe = build_pipeline(regressao_logistica({}), sampling=sampling)
    busca = GridSearchCV(
        pipe, GRADE, scoring="roc_auc", cv=CV, n_jobs=N_JOBS, error_score="raise"
    )
    busca.fit(split.X_train, split.y_train)
    return sem_prefixo(busca.best_params_), busca.best_score_, len(busca.cv_results_["params"])


# Espaço de busca do PSO (contínuo):
#   posição 0 = log10(C), entre 10^-3 e 10^3
#   posição 1 = penalidade:   abaixo de 0,5 -> l1, senão l2
#   posição 2 = class_weight: abaixo de 0,5 -> None, senão "balanced"
LIMITES_PSO = np.array([[-3.0, 3.0], [0.0, 1.0], [0.0, 1.0]])


def decodificar(particula):
    """Transforma a posição (números contínuos) em hiperparâmetros de verdade."""
    return {
        "C": float(10 ** particula[0]),
        "penalty": "l1" if particula[1] < 0.5 else "l2",
        "class_weight": None if particula[2] < 0.5 else "balanced",
    }


def pso(objetivo, limites, n_particulas=N_PARTICULAS, n_iteracoes=N_ITERACOES, semente=42):
    """Otimização por Enxame de Partículas (PSO), maximizando `objetivo`.

    Cada partícula é um candidato de hiperparâmetros e se move combinando:
      - inércia (w): continuar na direção em que já ia;
      - memória (c1): voltar ao melhor ponto que ELA já visitou;
      - enxame (c2): ir ao melhor ponto que o ENXAME inteiro achou.
    """
    w, c1, c2 = 0.7, 1.5, 1.5
    rng = np.random.default_rng(semente)
    baixo, alto = limites[:, 0], limites[:, 1]
    d = len(limites)

    pos = rng.uniform(baixo, alto, size=(n_particulas, d))
    vel = rng.uniform(-(alto - baixo), alto - baixo, size=(n_particulas, d)) * 0.1

    melhor_pos = pos.copy()
    melhor_val = np.array([objetivo(p) for p in pos])
    avaliacoes = n_particulas

    g = melhor_val.argmax()
    global_pos, global_val = melhor_pos[g].copy(), melhor_val[g]
    historico = [global_val]

    for _ in range(n_iteracoes):
        r1 = rng.random((n_particulas, d))
        r2 = rng.random((n_particulas, d))
        vel = w * vel + c1 * r1 * (melhor_pos - pos) + c2 * r2 * (global_pos - pos)
        pos = np.clip(pos + vel, baixo, alto)

        val = np.array([objetivo(p) for p in pos])
        avaliacoes += n_particulas

        melhorou = val > melhor_val
        melhor_pos[melhorou] = pos[melhorou]
        melhor_val[melhorou] = val[melhorou]

        g = melhor_val.argmax()
        if melhor_val[g] > global_val:
            global_pos, global_val = melhor_pos[g].copy(), melhor_val[g]
        historico.append(global_val)

    return global_pos, global_val, historico, avaliacoes


def otimizar_pso(split, sampling):
    """PSO com o mesmo critério do GridSearch: AUC (CV) no treino bruto."""

    def objetivo(particula):
        pipe = build_pipeline(regressao_logistica(decodificar(particula)), sampling=sampling)
        return cross_val_score(
            pipe, split.X_train, split.y_train, scoring="roc_auc", cv=CV, n_jobs=N_JOBS
        ).mean()

    melhor, nota, historico, avaliacoes = pso(objetivo, LIMITES_PSO)
    return decodificar(melhor), nota, avaliacoes, historico


# ----------------------------------------------------------------------
# Extra 4: SHAP
# ----------------------------------------------------------------------
def transformar_ate_modelo(pipe, X):
    """Aplica as etapas de transformação do pipeline (menos a última, o modelo).

    Etapas de reamostragem são puladas: só valem no treino, nunca em dados novos.
    """
    for _, etapa in pipe.steps[:-1]:
        if etapa is None or isinstance(etapa, str):  # "passthrough"
            continue
        if hasattr(etapa, "fit_resample"):  # SMOTE/ADASYN
            continue
        X = etapa.transform(X)
    return X


def explicar_shap(pipe, split, rotulo):
    """Calcula e salva a importância das variáveis (SHAP) do modelo final."""
    lr = pipe.steps[-1][1]
    Xt_tr = transformar_ate_modelo(pipe, split.X_train)
    Xt_te = transformar_ate_modelo(pipe, split.X_test)

    # Nomes das colunas depois do pré-processamento.
    if hasattr(Xt_tr, "columns"):
        nomes = list(Xt_tr.columns)
    elif Xt_tr.shape[1] == len(FEATURES):
        nomes = FEATURES
    else:
        nomes = [f"x{i}" for i in range(Xt_tr.shape[1])]
    Xt_tr, Xt_te = np.asarray(Xt_tr), np.asarray(Xt_te)

    try:
        import shap

        explicador = shap.LinearExplainer(lr, Xt_tr)
        valores = explicador.shap_values(Xt_te)
        if isinstance(valores, list):
            valores = valores[1]
        valores = np.asarray(valores)
        if valores.ndim == 3:
            valores = valores[:, :, 1]
        metodo = "shap.LinearExplainer"
    except ImportError:
        # Sem a biblioteca: para modelo linear o SHAP tem fórmula exata,
        # peso x (valor do paciente - média do treino).
        valores = (Xt_te - Xt_tr.mean(axis=0)) * lr.coef_[0]
        print("AVISO: biblioteca shap não instalada. Rode: pip install shap")
        metodo = "fórmula linear exata (biblioteca shap não instalada)"
        shap = None

    importancia = (
        pd.DataFrame({"Variável": nomes, "Importância (|SHAP| médio)": np.abs(valores).mean(axis=0)})
        .sort_values("Importância (|SHAP| médio)", ascending=False)
        .reset_index(drop=True)
    )

    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)

    ordem = importancia.iloc[::-1]
    plt.figure(figsize=(7, 4.5))
    plt.barh(ordem["Variável"], ordem["Importância (|SHAP| médio)"], color="#1f6fb5")
    plt.xlabel("|SHAP| médio (impacto na previsão, em log-odds)")
    plt.title(f"Importância das variáveis (SHAP) - {rotulo}")
    plt.tight_layout()
    plt.savefig(PASTA_FIGURAS / f"shap_importancia_{rotulo}.png", dpi=150)
    plt.close()

    if shap is not None:  # gráfico de pontos: só existe com a biblioteca shap
        shap.summary_plot(valores, Xt_te, feature_names=nomes, show=False)
        plt.tight_layout()
        plt.savefig(PASTA_FIGURAS / f"shap_resumo_{rotulo}.png", dpi=150)
        plt.close()

    # Explicação local: por que o modelo previu o que previu para UM paciente
    # (o primeiro do teste). Barras vermelhas empurram para "tem diabetes";
    # azuis, para "não tem".
    i = 0
    contrib = valores[i]
    ordem_p = np.argsort(np.abs(contrib))
    plt.figure(figsize=(7, 4.5))
    plt.barh(
        [nomes[j] for j in ordem_p],
        contrib[ordem_p],
        color=["#d62728" if contrib[j] > 0 else "#1f6fb5" for j in ordem_p],
    )
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Contribuição SHAP (log-odds)")
    plt.title(f"Explicação do paciente {i} do teste - {rotulo}")
    plt.tight_layout()
    plt.savefig(PASTA_FIGURAS / f"shap_paciente_{rotulo}.png", dpi=150)
    plt.close()

    return importancia, metodo


# ----------------------------------------------------------------------
# Extra 5: ensemble
# ----------------------------------------------------------------------
def montar_ensemble(parametros_lr):
    """Voto suave: média das probabilidades da logística, Random Forest e
    Gradient Boosting. Dentro do build_pipeline, a reamostragem só vê o treino
    de cada fold, para os três modelos."""
    return VotingClassifier(
        estimators=[
            ("lr", regressao_logistica(parametros_lr)),
            ("rf", RandomForestClassifier(n_estimators=300, random_state=42)),
            ("gb", GradientBoostingClassifier(random_state=42)),
        ],
        voting="soft",
    )


def avaliar(nome, pipe, split):
    """AUC (CV) só no treino; depois treina com todo o treino e testa uma vez."""
    nota_cv = cross_val_score(
        pipe, split.X_train, split.y_train, scoring="roc_auc", cv=CV, n_jobs=N_JOBS
    ).mean()
    pipe.fit(split.X_train, split.y_train)
    m = metricas(split.y_test, pipe.predict(split.X_test), pipe.predict_proba(split.X_test)[:, 1])
    return {"Modelo": nome, **m, "AUC (CV)": nota_cv}


# ----------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------
formato = lambda v: f"{v:.4f}"


def tabela(df, ocultar=("Parâmetros",)):
    """Imprime a tabela sem as colunas largas."""
    colunas = [c for c in df.columns if c not in ocultar]
    print(df[colunas].to_string(index=False, float_format=formato))


def executar_partes_1_a_3(split):
    """Roda e imprime as Partes 1, 2 e 3."""
    print("Modelo: Regressão Logística")

    print(f"\n=== Parte 1: baseline {PARAMETROS_BASE} (CSVs prontos, sem CV) ===")
    p1 = parte1_baseline()
    tabela(p1)

    print("\n=== Parte 2: GridSearchCV nos dados brutos (load_split + build_pipeline) ===")
    p2 = parte2_ajustada(split)
    tabela(p2)
    print("\nMelhores parâmetros por cenário:")
    for _, linha in p2.iterrows():
        print(f"  {linha['Cenário']:<7} {linha['Parâmetros']}")

    print("\n=== Parte 3: reprodução do artigo (lbfgs, cv=3, acurácia) ===")
    print("Só reproduz o artigo: o balanceamento vem ANTES da CV, então com SMOTE/ADASYN")
    print("a validação inclui exemplos sintéticos. Não usar para escolher modelo.")
    p3 = parte3_artigo()
    tabela(p3)
    print("\nMelhores parâmetros por cenário (artigo):")
    for _, linha in p3.iterrows():
        print(f"  {linha['Cenário']:<7} {linha['Parâmetros']}")

    return {
        "parte1_baseline": p1.to_dict("records"),
        "parte2_ajustada": p2.to_dict("records"),
        "parte3_artigo": p3.to_dict("records"),
    }


def executar_extras(split):
    """Roda os extras: SMOTE condicional, encoders, GridSearch x PSO, SHAP e ensemble."""
    print("=== Preparação ===")
    amostragem = escolher_amostragem(split.y_train)
    # Encoders: só olha as 7 características do modelo (os CSVs prontos).
    X_csv, y_csv = carregar(PASTA / "none" / "train.csv")
    escolher_encoder(X_csv, y_csv)

    print("\n=== Otimização: GridSearch x PSO ===")
    p_grid, nota_grid, n_grid = otimizar_grid(split, amostragem)
    print(f"GridSearch: {n_grid} combinações | AUC (CV) = {nota_grid:.4f} | {p_grid}")
    p_pso, nota_pso, n_pso, historico = otimizar_pso(split, amostragem)
    print(f"PSO:        {n_pso} avaliações  | AUC (CV) = {nota_pso:.4f} | {p_pso}")
    print(f"PSO, melhor AUC (CV) por iteração: início {historico[0]:.4f} -> fim {historico[-1]:.4f}")

    resultados = [
        avaliar("Reg. Logística (GridSearch)", build_pipeline(regressao_logistica(p_grid), sampling=amostragem), split),
        avaliar("Reg. Logística (PSO)", build_pipeline(regressao_logistica(p_pso), sampling=amostragem), split),
    ]

    # O otimizador é escolhido pelo AUC de VALIDAÇÃO CRUZADA (treino), nunca pelo teste.
    if nota_pso > nota_grid:
        escolhido, parametros_finais = "PSO", p_pso
    else:
        escolhido, parametros_finais = "GridSearch", p_grid
    print(f"Otimizador com melhor AUC (CV): {escolhido}")

    print("\n=== SHAP (IA explicável): Grid Search x PSO ===")
    shap_resultados = {}
    for rotulo, params in [("gridsearch", p_grid), ("pso", p_pso)]:
        pipe_shap = build_pipeline(regressao_logistica(params), sampling=amostragem)
        pipe_shap.fit(split.X_train, split.y_train)
        importancia, metodo = explicar_shap(pipe_shap, split, rotulo)
        shap_resultados[rotulo] = importancia
        print(f"\nModelo: {rotulo} | Método: {metodo}")
        print(importancia.to_string(index=False, float_format=formato))
    print(f"\nGráficos salvos em: {PASTA_FIGURAS}")

    print("\n=== Ensemble (voto suave: logística + Random Forest + Gradient Boosting) ===")
    resultados.append(
        avaliar("Ensemble (LR + RF + GB)", build_pipeline(montar_ensemble(parametros_finais), sampling=amostragem), split)
    )

    print("\n=== Comparação final (conjunto de teste) ===")
    print(pd.DataFrame(resultados).to_string(index=False, float_format=formato))

    return {
        "amostragem": amostragem,
        "gridsearch": {"parametros": p_grid, "auc_cv": nota_grid, "combinacoes": n_grid},
        "pso": {"parametros": p_pso, "auc_cv": nota_pso, "avaliacoes": n_pso},
        "otimizador_escolhido": escolhido,
        "shap": {k: v.to_dict("records") for k, v in shap_resultados.items()},
        "comparacao_final": resultados,
    }


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message=".*penalty.*")

    split = load_split()  # dados brutos, 80/20 estratificado, semente 0

    registro = {"partes_1_a_3": executar_partes_1_a_3(split)}
    print("\n" + "=" * 70)
    print("EXTRAS: SMOTE condicional, encoders, PSO, SHAP e ensemble")
    print("=" * 70 + "\n")
    registro["extras"] = executar_extras(split)

    caminho = salvar_json("regressao_logistica.json", registro)
    print(f"\nHiperparâmetros e métricas salvos em: {caminho}")


if __name__ == "__main__":
    main()