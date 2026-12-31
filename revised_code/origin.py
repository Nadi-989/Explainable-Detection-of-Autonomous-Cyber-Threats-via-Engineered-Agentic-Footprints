"""Labelled authorship test: do the automation-proxy features separate
LLM-written from human-written e-mail of the same intent? (Greco et al. corpus)
Also: weakly labelled network comparison on NSL-KDD attack families."""
import sys, re, html, csv, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, shap
from scipy import stats
from scipy.sparse.csgraph import connected_components
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import *
from sklearn.pipeline import Pipeline
from features import *
from audit import FAM
D, G = sys.argv[1], sys.argv[2]; R = "results/"
SP = load_spam(f"{D}/spambase.csv"); RAW = list(SP[0].columns)
CH = {"%3B": ";", "%28": "(", "%5B": "[", "%21": "!", "%24": "$", "%23": "#"}

def clean(t):
    t = html.unescape(str(t))
    for p in (r"https?://\S+|www\.\S+", r"\S+@\S+", r"<[^>]+>", r"\[[^\]]*\]"): t = re.sub(p, " ", t)
    return " ".join(t.split())
def spam_features(t):
    w = re.findall(r"[A-Za-z0-9]+", t); n = max(len(w), 1); low = pd.Series([x.lower() for x in w]).value_counts()
    caps = [len(x) for x in re.findall(r"[A-Z]+", t)] or [1]
    r = {}
    for c in RAW:
        if c.startswith("word_freq_"): r[c] = 100*low.get(c[10:].lower(), 0)/n
        elif c.startswith("char_freq_"): r[c] = 100*t.count(CH[c[10:]])/max(len(t), 1)
    r["capital_run_length_average"] = np.mean(caps); r["capital_run_length_longest"] = max(caps); r["capital_run_length_total"] = sum(caps)
    return r
def read(path, col):
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8", errors="replace", newline="") as f: rows = list(csv.reader(f, skipinitialspace=False))
    h = rows[0]; k = h.index(col)
    if len(h) == 2:            # text,label : text may contain unquoted commas
        return [",".join(r[:-1]) for r in rows[1:] if len(r) >= 2]
    return [r[k] for r in rows[1:] if len(r) == len(h)]
def load_mail(words=None):
    P = []
    for o in ("human", "llm"):
        for i in ("phishing", "legit"):
            tx = read(f"{G}/{o}-generated/{i}.csv", "body" if o == "human" else "text")
            P += [dict(origin=o, intent=i, raw=t) for t in tx]
    M = pd.DataFrame(P); n0 = M.groupby(["origin", "intent"]).size()
    M["text"] = M.raw.map(clean); M["key"] = M.text.str.lower()
    M = M[M.text.str.split().str.len() >= 20].drop_duplicates("key").reset_index(drop=True)
    if words: M["text"] = M.text.map(lambda t: " ".join(t.split()[:words]))
    F = pd.DataFrame([spam_features(t) for t in M.text])[RAW]
    V = TfidfVectorizer(sublinear_tf=True).fit_transform(M.key)
    A = NearestNeighbors(radius=.2, metric="cosine").fit(V).radius_neighbors_graph(V)
    M["group"] = connected_components(A, directed=False)[1]
    return M, F, n0
def boot_auc(a, b, B=2000, seed=0):
    r = np.random.default_rng(seed); f = lambda a, b: stats.mannwhitneyu(a, b).statistic/(len(a)*len(b))
    s = [f(r.choice(a, len(a)), r.choice(b, len(b))) for _ in range(B)]
    return f(a, b), *np.percentile(s, [2.5, 97.5]), stats.mannwhitneyu(a, b).pvalue
def holm(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); m = 0
    for i, k in enumerate(o): m = max(m, min(1, (len(p)-i)*p[k])); q[k] = m
    return q
AP = COMPONENTS["Spambase"] + ["ap_capital_volume", "ap_composite"]
def uni(M, F, tag):
    rows = []
    for intent in ("phishing", "legit"):
        s = M.intent == intent
        # composite standardised on human e-mail only, then applied to both
        fb = FeatureBuilder("Spambase", "full").fit(F[s & (M.origin == "human")]); Z = fb.transform(F[s]); o = M.origin[s]
        for f in AP + ["spammy_words", "char_freq_%21", "char_freq_%24", "capital_run_length_average", "word_freq_your"]:
            a, b = Z[f][o == "llm"].values, Z[f][o == "human"].values
            rows.append(dict(view=tag, intent=intent, feature=f, median_llm=np.median(a), median_human=np.median(b),
                             mean_llm=a.mean(), mean_human=b.mean(), **dict(zip(("auc","lo","hi","p"), boot_auc(a, b))), n_llm=len(a), n_human=len(b)))
    d = pd.DataFrame(rows); d["p_holm"] = holm(d.p); return d
def gb(): return GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=.1, random_state=42)
def origin_job(X, y, g, cfg, r):
    out = []
    for i, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=100+r).split(X, y, g)):
        p = Pipeline([("features", FeatureBuilder("Spambase", cfg)), ("clf", gb())]).fit(X.iloc[tr], y.iloc[tr])
        s = p.predict_proba(X.iloc[te])[:, 1]; out.append(dict(config=cfg, rep=10*r+i, auc=roc_auc_score(y.iloc[te], s), mcc=matthews_corrcoef(y.iloc[te], s > .5)))
    return out
def arm_job(X, y, g, r, arm):
    out = []
    for i, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=100+r).split(X, y, g)):
        p = Pipeline([("features", FeatureBuilder("Spambase", "full")), ("clf", gb())]).fit(X.iloc[tr], y.iloc[tr])
        Z = p[0].transform(X.iloc[te]); v = np.abs(shap.TreeExplainer(p[1]).shap_values(Z)).mean(0); im = pd.Series(v, Z.columns)
        rk = im.rank(ascending=False); ap = [c for c in Z if c.startswith("ap_")]
        out.append(dict(arm=arm, rep=10*r+i, mcc=matthews_corrcoef(y.iloc[te], p.predict(X.iloc[te])), ap_share=im[ap].sum()/im.sum(),
                        **{f"rank_{c}": rk[c] for c in ap}))
    return out
if __name__ == "__main__":
    M, F, n0 = load_mail(); print("read\n", n0, "\nkept\n", M.groupby(["origin", "intent"]).agg(n=("text", "size"), groups=("group", "nunique"), words=("text", lambda s: s.str.split().str.len().median())))
    U = [uni(M, F, "full text")]; M8, F8, _ = load_mail(80); U.append(uni(M8, F8, "first 80 words"))
    pd.concat(U).to_csv(R+"origin_univariate.csv", index=False); print(pd.concat(U).round(3).to_string())
    P = Parallel(n_jobs=2); s = M.intent == "phishing"
    Xo, yo, go = F[s].reset_index(drop=True), (M.origin[s] == "llm").astype(int).reset_index(drop=True), M.group[s].values
    O = pd.DataFrame(sum(P(delayed(origin_job)(Xo, yo, go, c, r) for c in ("raw", "eng", "full", "raw+ap") for r in range(10)), [])); O.to_csv(R+"origin_classifier.csv", index=False)
    print(O.groupby("config")[["auc", "mcc"]].agg(["mean", "std"]).round(3))
    J = []
    for arm in ("human", "llm"):
        m = M.origin == arm; X, y, g = F[m].reset_index(drop=True), (M.intent[m] == "phishing").astype(int).reset_index(drop=True), M.group[m].values
        J += [delayed(arm_job)(X, y, g, r, arm) for r in range(10)]
    A = pd.DataFrame(sum(P(J), [])); A.to_csv(R+"origin_arms.csv", index=False); print(A.groupby("arm").mean().T.round(3))
    # Spambase-trained detector applied to the e-mail corpus
    p = Pipeline([("features", FeatureBuilder("Spambase", "full")), ("clf", gb())]).fit(SP[0], SP[1])
    M["flag"] = p.predict(F); T = M.groupby(["origin", "intent"]).flag.mean(); print("Spambase-trained flag rate\n", T); T.to_csv(R+"transfer.csv")
    # network: attack families, full training file
    X, y, lab = load_nsl(f"{D}/nsl_train.csv"); fam = lab.map(FAM); Z = FeatureBuilder("NSL-KDD", "raw+ap").fit(X).transform(X)
    rows = []
    auc = lambda a, b: stats.mannwhitneyu(a, b).statistic/(len(a)*len(b))
    for f in COMPONENTS["NSL-KDD"] + ["ap_composite", "count", "srv_count", "serror_rate", "dst_host_count", "diff_srv_rate"]:
        v = Z[f]; vol = fam.isin(["DoS", "Probe"]); con = fam.isin(["R2L", "U2R"]); nor = fam == "Normal"
        rows.append(dict(feature=f, auc_vol_vs_content=auc(v[vol], v[con]), auc_vol_vs_content_guess=auc(v[vol | (lab == "guess_passwd")], v[con & (lab != "guess_passwd")]),
             auc_vol_vs_normal=auc(v[vol], v[nor]), auc_content_vs_normal=auc(v[con], v[nor]), med_vol=v[vol].median(), med_con=v[con].median(), med_norm=v[nor].median(), p95_norm=v[nor].quantile(.95)))
    N = pd.DataFrame(rows); N.to_csv(R+"nsl_families.csv", index=False); print(N.round(3).to_string())
    print("burst flag rate by family", Z.ap_burst_flag.groupby(fam).mean().round(3).to_dict()); print("count/s >=10 (count>=20) in normal", float((Z["count"][fam == "Normal"] >= 20).mean()))
    print("duration==0 share", float((X.duration == 0).mean()), "spearman(intensity,count)", stats.spearmanr(Z.ap_conn_intensity, Z["count"])[0])
