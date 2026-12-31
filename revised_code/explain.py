"""Interpretability: impurity, permutation and SHAP importance computed in every
fold; family shares; agreement; feature-vs-constituent comparison; figures data."""
import sys, warnings, pickle; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, shap
from scipy import stats
from sklearn.inspection import permutation_importance
import run_eval as E
from features import *
R = "results/"; rows = []; W = []; keep = {}
fam = lambda c: "proxy" if c.startswith("ap_") else ("engineered" if c in ENG else "raw")
for ds in E.DATA:
    X, y, _ = E.DATA[ds]
    ENG = set(FeatureBuilder(ds, "eng").fit(X, y).names_) - set(FeatureBuilder(ds, "raw").fit(X, y).names_)
    for i, (tr, te) in enumerate(E.folds(ds)):
        p = E.pipe(ds, E.BEST[ds]).fit(X.iloc[tr], y.iloc[tr]); Z = p[0].transform(X.iloc[te]); m = p[-1]
        S = Z.sample(min(400, len(Z)), random_state=1); v = shap.TreeExplainer(m).shap_values(S)
        v = v[1] if isinstance(v, list) else (v[:, :, 1] if v.ndim == 3 else v)
        im = pd.DataFrame({"impurity": m.feature_importances_, "SHAP": np.abs(v).mean(0),
             "permutation": permutation_importance(m, Z, y.iloc[te], n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=2).importances_mean}, index=Z.columns)
        if i == 0: keep[ds] = (v, S)
        rk = im.rank(ascending=False); top = im.index[(rk <= 20).any(axis=1)]
        r3 = im.loc[top].rank(); k, n = 3, len(top); s = ((r3.sum(axis=1) - r3.sum(axis=1).mean())**2).sum(); W.append(dict(dataset=ds, fold=i, W=12*s/(k*k*(n**3-n)), n=n,
              rho_gs=stats.spearmanr(im.impurity, im.SHAP)[0], rho_ps=stats.spearmanr(im.permutation, im.SHAP)[0]))
        for c in im.index: rows.append(dict(dataset=ds, fold=i, feature=c, family=fam(c), **im.loc[c], **{f"rank_{k}": rk.loc[c, k] for k in im}))
    print(ds, flush=True)
I = pd.DataFrame(rows); I.to_csv(R+"importance.csv", index=False); W = pd.DataFrame(W); W.to_csv(R+"agreement.csv", index=False); print(W.groupby("dataset").mean().round(3))
pickle.dump(keep, open(R+"shap.pkl", "wb"))
for ds, d in I.groupby("dataset"):
    a = d.groupby("feature")[["impurity","permutation","SHAP","rank_impurity","rank_permutation","rank_SHAP"]].mean().sort_values("rank_SHAP"); a["sd_rank"] = d.groupby("feature").rank_SHAP.std()
    print(ds, len(a)); print(a.head(8).round(4)); print(a[a.index.str.startswith("ap_")].round(4))
    sh = d.groupby(["fold", "family"]).SHAP.sum().unstack(); sh = sh.div(sh.sum(axis=1), axis=0); print((100*sh).agg(["mean", "std"]).round(1), d[d.fold == 0].family.value_counts().to_dict())
# each proxy feature against its own constituents
rows = []
for ds in E.DATA:
    X, y, _ = E.DATA[ds]; Z = FeatureBuilder(ds, "full").fit(X, y).transform(X); base = [c for c in Z if not c.startswith("ap_")]
    A = lambda c: (lambda a: max(a, 1-a))(E.roc_auc_score(y, Z[c]))
    signed = lambda c: E.roc_auc_score(y, Z[c])
    for f in [c for c in Z if c.startswith("ap_") and c != "ap_composite"] + ["ap_composite"]:
        cons = CONSTITUENTS.get(f) or [c for g in COMPONENTS[ds] for c in CONSTITUENTS[g]]; b = max(cons, key=A)
        rho = {c: abs(stats.spearmanr(Z[f], Z[c])[0]) for c in base if Z[c].nunique() > 1}; r = max(rho, key=rho.get)
        rows.append(dict(dataset=ds, feature=f, auc=signed(f), best_constituent=b, auc_const=signed(b), closest=r, rho=rho[r]))
C = pd.DataFrame(rows); C.to_csv(R+"constituents.csv", index=False); print(C.round(3).to_string())
