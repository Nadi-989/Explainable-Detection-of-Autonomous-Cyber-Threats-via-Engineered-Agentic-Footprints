"""Main evaluation: two complementary protocols, ablation, aggregation, grouping,
prevalence shift, held-out NSL-KDD test, full-corpus sensitivity."""
import sys, warnings, time, itertools; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import *
from features import *
D, T = sys.argv[1], sys.argv[2]; R = "results/"
SEEDS = [42, 7, 123, 2024, 99]
DATA = {"NSL-KDD": load_nsl(f"{D}/nsl_train.csv", 10000), "Phishing": load_phish(f"{D}/phishing.csv"),
        "Spambase": load_spam(f"{D}/spambase.csv")}
BEST = {"NSL-KDD": "Random Forest", "Phishing": "Random Forest", "Spambase": "Gradient Boosting"}

def clf(name, rs=42):
    return {"Logistic Regression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced", random_state=rs),
     "Decision Tree": lambda: DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=rs),
     "Random Forest": lambda: RandomForestClassifier(n_estimators=200, max_depth=16, class_weight="balanced", n_jobs=1, random_state=rs),
     "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.1, random_state=rs),
     "SVM (RBF)": lambda: SVC(kernel="rbf", C=2.0, class_weight="balanced", random_state=rs)}[name]()
ALGOS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "SVM (RBF)"]
def pipe(ds, algo, rs=42, config="full", agg="zsum"):
    s = [("features", FeatureBuilder(ds, config, agg))]
    if algo in ("Logistic Regression", "SVM (RBF)"): s.append(("scale", StandardScaler()))
    return Pipeline(s + [("clf", clf(algo, rs))])
def score(p, X): return p.decision_function(X) if hasattr(p[-1], "decision_function") else p.predict_proba(X)[:, 1]
def met(y, yh, s):
    tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
    return dict(acc=(tp+tn)/len(y), prec=precision_score(y, yh), rec=recall_score(y, yh), f1=f1_score(y, yh),
                auc=roc_auc_score(y, s), mcc=matthews_corrcoef(y, yh), tpr=tp/(tp+fn), fpr=fp/(fp+tn))
def job(ds, algo, tr, te, rs=42, config="full", agg="zsum", **tag):
    X, y, _ = DATA[ds]; p = pipe(ds, algo, rs, config, agg).fit(X.iloc[tr], y.iloc[tr])
    return dict(dataset=ds, algorithm=algo, config=config, agg=agg, **tag,
                **met(y.iloc[te], p.predict(X.iloc[te]), score(p, X.iloc[te])))
par = Parallel(n_jobs=2, verbose=0)
def folds(ds, seed=42):
    X, y, _ = DATA[ds]; return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
def groups(ds): return DATA[ds][0].groupby(list(DATA[ds][0].columns), sort=False).ngroup().values

def main():
    t = time.time()
    # Protocol A: five random 75/25 splits; Protocol B: stratified 5-fold
    J = []
    for ds in DATA:
        n = len(DATA[ds][1])
        for a in ALGOS:
            for i, (tr, te) in enumerate(folds(ds)): J.append(delayed(job)(ds, a, tr, te, protocol="5-fold", rep=i))
            for s in SEEDS:
                tr, te = train_test_split(np.arange(n), test_size=.25, random_state=s, stratify=DATA[ds][1])
                J.append(delayed(job)(ds, a, tr, te, rs=s, protocol="5-seed", rep=s))
    pd.DataFrame(par(J)).to_csv(R+"protocols.csv", index=False); print("protocols", time.time()-t, flush=True)
    # overlap between the five random test partitions
    o = []
    for ds in DATA:
        n = len(DATA[ds][1]); S = [set(train_test_split(np.arange(n), test_size=.25, random_state=s, stratify=DATA[ds][1])[1]) for s in SEEDS]
        o.append(dict(dataset=ds, mean_pairwise=np.mean([len(a&b)/len(a) for a,b in itertools.combinations(S,2)]), ever_tested=len(set.union(*S))/n))
    pd.DataFrame(o).to_csv(R+"overlap.csv", index=False)
    # Grouped CV: identical feature vectors never cross folds
    J = []
    for ds in DATA:
        X, y, _ = DATA[ds]; g = groups(ds)
        for a in ALGOS:
            for i, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g)):
                J.append(delayed(job)(ds, a, tr, te, protocol="grouped", rep=i))
    pd.DataFrame(par(J)).to_csv(R+"grouped.csv", index=False); print("grouped", time.time()-t, flush=True)
    # Ablation: 10 x 5-fold repeated CV
    J = [delayed(job)(ds, BEST[ds], tr, te, config=c, protocol="10x5", rep=10*r+i)
         for ds in DATA for c in ("raw", "eng", "full", "raw+ap") for r in range(10) for i, (tr, te) in enumerate(folds(ds, 100+r))]
    pd.DataFrame(par(J)).to_csv(R+"ablation.csv", index=False); print("ablation", time.time()-t, flush=True)
    # Aggregation rules (10 x 5-fold, same partitions)
    J = [delayed(job)(ds, BEST[ds], tr, te, config="full", agg=g, protocol="10x5", rep=10*r+i)
         for ds in DATA for g in ("none", "rank", "max", "pca", "lr", "count") for r in range(10) for i, (tr, te) in enumerate(folds(ds, 100+r))]
    pd.DataFrame(par(J)).to_csv(R+"aggregation.csv", index=False); print("aggregation", time.time()-t, flush=True)
    # composite alone (test-fold AUC)
    rows = []
    for ds in DATA:
        X, y, _ = DATA[ds]
        for g in ("zsum", "rank", "max", "pca", "lr", "count"):
            for i, (tr, te) in enumerate(folds(ds)):
                fb = FeatureBuilder(ds, "raw+ap", g).fit(X.iloc[tr], y.iloc[tr])
                rows.append(dict(dataset=ds, agg=g, rep=i, auc=roc_auc_score(y.iloc[te], fb.transform(X.iloc[te]).ap_composite)))
    pd.DataFrame(rows).to_csv(R+"composite_auc.csv", index=False)
    # NSL-KDD: full training file CV, and official KDDTest+
    Xa, ya, _ = load_nsl(f"{D}/nsl_train.csv"); Xt, yt, lt = load_nsl(T)
    rows = []
    for c in ("raw", "eng", "full"):
        for a in (["Random Forest"] if c != "full" else ALGOS[:4]):
            p = pipe("NSL-KDD", a, config=c)
            if a == "Random Forest": p[-1].set_params(n_jobs=2)
            p.fit(Xa, ya); yh = p.predict(Xt); m = met(yt, yh, score(p, Xt))
            m["rec_seen"] = yh[(yt==1).values & lt.isin(set(LT)).values].mean(); m["rec_novel"] = yh[(yt==1).values & ~lt.isin(set(LT)).values].mean()
            rows.append(dict(eval="KDDTest+", algorithm=a, config=c, **m))
    for i, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(Xa, ya)):
        p = pipe("NSL-KDD", "Random Forest"); p[-1].set_params(n_jobs=2); p.fit(Xa.iloc[tr], ya.iloc[tr])
        rows.append(dict(eval="full 5-fold", algorithm="Random Forest", config="full", rep=i, **met(ya.iloc[te], p.predict(Xa.iloc[te]), score(p, Xa.iloc[te]))))
    pd.DataFrame(rows).to_csv(R+"nsl_full.csv", index=False); print("done", time.time()-t, flush=True)
if __name__ == "__main__":
    LT = set(load_nsl(f"{D}/nsl_train.csv")[2]); main()
