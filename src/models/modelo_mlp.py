"""MLP: baseline, encoders, GridSearchCV, PSO e SHAP no protocolo do grupo."""
import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from threadpoolctl import threadpool_limits
from src.data import load_split
from src.data.schema import SAMPLING_METHODS
from src.preprocessing import build_pipeline
from src.models.knn_preparation import age_encoder, AGE_REPRESENTATIONS
from src.utils.paths import RAW_DIR, RESULTS_DIR

SEED = 42  # semente da rede; a divisão oficial continua com SEED=0 do grupo


def pipeline(sampling, representation='anos', params=None, memory=None):
    model = MLPClassifier(max_iter=1000, random_state=SEED, **(params or {}))
    pipe = build_pipeline(model, sampling)
    pipe.steps.insert(2, ('age', age_encoder(representation)))
    pipe.memory = memory
    return pipe


def evaluate(pipe, X, y):
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X)[:, list(pipe.classes_).index(1)]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                auc=roc_auc_score(y, proba), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


# Espaço comum: arquitetura, ativação, regularização, taxa de aprendizagem.
# PSO explora log10(alpha) e log10(learning_rate_init) continuamente.
ARCH = [(16, 8), (32, 16), (64,), (100,)]
ACT = ['relu', 'tanh']
GRID = {'model__hidden_layer_sizes': ARCH, 'model__activation': ACT,
        'model__alpha': [0.0001, 0.01], 'model__learning_rate_init': [0.001, 0.01]}
BOUNDS = np.array([[0, len(ARCH)-1], [0, len(ACT)-1], [-4, -2], [-3, -2]], dtype=float)


def decode(position):
    a,b,c,d = np.clip(position, BOUNDS[:,0], BOUNDS[:,1])
    return dict(hidden_layer_sizes=ARCH[int(np.rint(a))], activation=ACT[int(np.rint(b))],
                alpha=float(10**c), learning_rate_init=float(10**d))


def pso(objective, particles=5, iterations=4, seed=SEED):
    rng = np.random.default_rng(seed)
    low, high = BOUNDS.T
    span = high-low
    x = rng.uniform(low, high, size=(particles, 4))
    v = rng.uniform(-0.15*span, 0.15*span, size=x.shape)
    personal = x.copy()
    pscore = np.array([objective(z) for z in x])
    best = personal[np.argmax(pscore)].copy()
    best_score = float(max(pscore))
    history = [best_score]
    for i in range(iterations):
        v = 0.7*v + 1.5*rng.random(x.shape)*(personal-x) + 1.5*rng.random(x.shape)*(best-x)
        v = np.clip(v, -span, span)
        x = np.clip(x+v, low, high)
        scores = np.array([objective(z) for z in x])
        improved = scores > pscore
        personal[improved], pscore[improved] = x[improved], scores[improved]
        best = personal[np.argmax(pscore)].copy()
        best_score = float(max(pscore))
        history.append(best_score)
        print(f'  PSO iteração {i+1}/{iterations}: AUC CV={best_score:.4f}', flush=True)
    return decode(best), best_score, history


def transform_features(pipe, X):
    for name, step in pipe.steps[:-1]:
        if name == 'sampling' or step is None or step == 'passthrough':
            continue
        X = step.transform(X)
    return X


def explain(pipe, split, folder, label):
    import shap
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    train = transform_features(pipe, split.X_train)
    test = transform_features(pipe, split.X_test)
    names = list(train.columns)
    background = train.sample(n=min(40, len(train)), random_state=SEED)
    model = pipe.named_steps['model']
    def predict(z):
        return model.predict_proba(pd.DataFrame(z, columns=names))[:, list(model.classes_).index(1)]
    # Explicação model-agnostic da probabilidade de diabetes; fundo real de treino.
    explainer = shap.Explainer(predict, background, algorithm='permutation', seed=SEED)
    values = explainer(test, max_evals=10*(2*len(names)+1), silent=True)
    importance = pd.DataFrame({'feature': names, 'mean_abs_shap': np.abs(values.values).mean(axis=0)}).sort_values('mean_abs_shap', ascending=False)
    importance.to_csv(folder / f'shap_importancia_{label}.csv', index=False)
    shap.plots.bar(values, max_display=len(names), show=False)
    plt.tight_layout(); plt.savefig(folder / f'shap_importancia_{label}.png', dpi=180, bbox_inches='tight'); plt.close()
    shap.plots.beeswarm(values, max_display=len(names), show=False)
    plt.tight_layout(); plt.savefig(folder / f'shap_impacto_{label}.png', dpi=180, bbox_inches='tight'); plt.close()
    print(f'SHAP {label}:\n{importance.to_string(index=False)}', flush=True)


def run(raw_dir=RAW_DIR, results_dir=RESULTS_DIR, folds=5, particles=5, iterations=4, quick=False, skip_shap=False):
    split = load_split(raw_dir)
    X, y = split.X_train, split.y_train
    out = Path(results_dir) / 'mlp'; out.mkdir(parents=True, exist_ok=True)
    cv = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=0).split(X, y))
    print(f'Treino={len(y)}, teste={len(split.y_test)}; classes treino={y.value_counts().to_dict()}', flush=True)
    rows, encoder_rows, fitted, balance_rows = [], [], {}, []
    grid = GRID if not quick else {k: v[:1] for k,v in GRID.items()}
    with tempfile.TemporaryDirectory(prefix='mlp_cache_') as cache, threadpool_limits(limits=1):
        def make(s, r='anos', p=None): return pipeline(s, r, p, cache)
        def scores(pipe):
            return cross_val_score(pipe, X, y, cv=cv, scoring='roc_auc', n_jobs=1, error_score='raise')
        def store(s, kind, r, pipe, score, fit=True):
            if fit: pipe.fit(X, y)
            fitted[(s,kind)] = pipe
            rows.append(dict(sampling=s, metodo=kind, encoder=r, cv_auc=float(score),
                             parametros=json.dumps(pipe.named_steps['model'].get_params(), default=str)))
        for s in SAMPLING_METHODS:
            print(f'\n--- {s.upper()} ---', flush=True)
            baseline_scores = {}
            for r in AGE_REPRESENTATIONS:
                pipe = make(s,r)
                sc = scores(pipe)
                baseline_scores[r] = float(sc.mean())
                encoder_rows.append(dict(sampling=s, encoder=r, cv_auc=sc.mean(), cv_std=sc.std()))
            baseline = make(s)
            store(s, 'baseline', 'anos', baseline, baseline_scores['anos'])
            sampler = baseline.named_steps['sampling']
            before = y.value_counts()
            after = before
            # ADASYN pode gerar quantidade diferente da meta: medir o retorno real.
            if sampler != 'passthrough':
                from sklearn.base import clone
                _, yr = clone(sampler).fit_resample(baseline.named_steps['clinical'].transform(X), y)
                after = pd.Series(yr).value_counts()
            balance_rows.append(dict(sampling=s, antes_0=int(before.get(0,0)), antes_1=int(before.get(1,0)), depois_0=int(after.get(0,0)), depois_1=int(after.get(1,0))))
            r = max(AGE_REPRESENTATIONS, key=baseline_scores.get)
            print(f'Encoder escolhido por CV: {r}; GridSearch', flush=True)
            search = GridSearchCV(make(s,r), grid, cv=cv, scoring='roc_auc', n_jobs=1, error_score='raise')
            search.fit(X,y)
            store(s,'gridsearch',r,search.best_estimator_,search.best_score_,fit=False)
            pd.DataFrame(search.cv_results_).to_csv(out/f'grid_cv_{s}.csv',index=False)
            print(f'Grid: AUC CV={search.best_score_:.4f}; {search.best_params_}', flush=True)
            seen = {}
            def objective(z):
                params = decode(z)
                key = tuple(params.items())
                if key not in seen: seen[key] = float(scores(make(s,r,params)).mean())
                return seen[key]
            params, best, history = pso(objective, particles, iterations)
            store(s,'pso',r,make(s,r,params),best)
            pd.DataFrame({'iteracao': range(len(history)), 'melhor_auc_cv': history}).to_csv(out/f'pso_convergencia_{s}.csv',index=False)
        winner = max(rows, key=lambda row: row['cv_auc'])
        # Escolha anterior a qualquer consulta de métricas de teste.
        pd.DataFrame(encoder_rows).to_csv(out/'encoders.csv',index=False)
        pd.DataFrame(balance_rows).to_csv(out/'balanceamento.csv',index=False)
        for row in rows:
            pipe = fitted[(row['sampling'],row['metodo'])]
            row.update(evaluate(pipe,split.X_test,split.y_test))
            pipe.memory = None
            joblib.dump(pipe,out/f"mlp_{row['sampling']}_{row['metodo']}.joblib")
        result = pd.DataFrame(rows)
        result.to_csv(out/'resultados.csv',index=False)
        (out/'selecao.json').write_text(json.dumps(winner,indent=2,default=str),encoding='utf-8')
        print('\nRESULTADOS\n'+result.drop(columns='parametros').to_string(index=False),flush=True)
        print(f"Selecionado por CV: {winner['sampling']} / {winner['metodo']}",flush=True)
        if not skip_shap:
            # Mesmo cenário para comparação visual GridSearch x PSO.
            for kind in ('gridsearch','pso'):
                explain(fitted[(winner['sampling'],kind)],split,out,kind)
        print(f'Arquivos em {out}',flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir',type=Path,default=RAW_DIR)
    parser.add_argument('--results-dir',type=Path,default=RESULTS_DIR)
    parser.add_argument('--folds',type=int,default=5)
    parser.add_argument('--particles',type=int,default=5)
    parser.add_argument('--iterations',type=int,default=4)
    parser.add_argument('--quick',action='store_true',help='Somente teste de funcionamento, não usar como resultado final')
    parser.add_argument('--skip-shap',action='store_true')
    args = parser.parse_args()
    run(args.raw_dir,args.results_dir,args.folds,args.particles,args.iterations,args.quick,args.skip_shap)
