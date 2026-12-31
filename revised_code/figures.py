import sys, pickle, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, shap
from matplotlib.patches import FancyBboxPatch
import run_eval as E
from sklearn.metrics import roc_curve, roc_auc_score
R, F = "results/", "figures/"; C = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919"]; INK, INK2, GR = "#191919", "#666666", "#dddddd"
mpl.rcParams.update({"font.family": "Liberation Serif", "font.size": 8, "axes.edgecolor": "#999999", "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
  "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 400, "legend.frameon": False})
DS = ["NSL-KDD", "Phishing", "Spambase"]; W = 3.35
def save(n): plt.savefig(F+n+".png", bbox_inches="tight", pad_inches=.02, facecolor="white"); plt.close()
def pipeline():
    f, ax = plt.subplots(figsize=(W, 3.05)); f.subplots_adjust(0, 0, 1, 1); ax.set(xlim=(-1, 101), ylim=(-1, 101)); ax.axis("off")
    def box(x, y, w, h, t, s="", fc="#f3f6fb", ec="#257de0"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fc, ec=ec, lw=.7))
        ax.text(x+w/2, y+h/2+(2.4 if s else 0), t, ha="center", va="center", fontsize=7, weight="bold", color=INK)
        if s: ax.text(x+w/2, y+h/2-3.2, s, ha="center", va="center", fontsize=6.2, color=INK2, linespacing=1.05)
    def arr(x0, y0, x1, y1): ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=.7, color=INK2, shrinkA=0, shrinkB=0, mutation_scale=6))
    for x, t, s in [(0, "NSL-KDD", "network connections"), (34.5, "Phishing", "URL attributes"), (69, "Spambase", "e-mail statistics")]:
        box(x, 86, 31, 13, t, s); arr(x+15.5, 86, x+15.5, 80)
    ax.add_patch(FancyBboxPatch((0, 38), 100, 42, boxstyle="round,pad=0,rounding_size=1.5", fc="none", ec=INK2, lw=.7, ls=(0, (3, 2))))
    ax.text(2, 76, "Re-fitted on the training part of every split, per dataset", fontsize=6.4, color=INK2, va="center", style="italic")
    box(3, 60, 45, 13, "Standard features", "Table IV"); box(52, 60, 45, 13, "Automation proxies", "Table V", "#fdf3ec", "#f47230")
    arr(25.5, 60, 25.5, 54); arr(74.5, 60, 74.5, 54); box(3, 41, 94, 13, "Five classifiers", "LR, DT, RF, GB, RBF-SVM")
    for x, w, t, s in [(0, 31, "Evaluation", "5 splits, 5-fold,\ngrouped, KDDTest+"), (34.5, 31, "Explanation", "impurity, permutation,\nSHAP"), (69, 31, "Construct validity", "constituents, human-\nvs. LLM-written mail")]:
        arr(x+w/2, 38, x+w/2, 32); box(x, 15, w, 17, t); 
        ax.texts[-1].set_y(28); ax.text(x+w/2, 20.7, s, ha="center", va="center", fontsize=6.2, color=INK2, linespacing=1.05); arr(x+w/2, 15, x+w/2, 10)
    box(0, 0, 100, 10, "Per-domain classification with audited attributions"); save("fig1")
def mcc():
    P = pd.read_csv(R+"protocols.csv"); G = pd.read_csv(R+"grouped.csv"); S = {"LR": 0, "DT": 1, "RF": 2, "GB": 3, "SVM": 4}
    f, axs = plt.subplots(1, 3, figsize=(W, 2.05), sharey=True); f.subplots_adjust(wspace=.12)
    for ax, ds in zip(axs, DS):
        for d, c, m, dx, l in [(P[P.protocol == "5-fold"], C[0], "o", -.15, "Record-level folds"), (G, C[1], "s", .15, "Duplicate-grouped folds")]:
            g = d[d.dataset == ds].groupby("algorithm").mcc.agg(["mean", "std"]).loc[E.ALGOS]
            ax.errorbar(np.arange(5)+dx, g["mean"], g["std"], fmt=m, ms=4, color=c, lw=1, label=l)
        ax.set_xticks(range(5), list(S), fontsize=6.3); ax.set_title(ds, fontsize=8); ax.grid(axis="y", color=GR, lw=.5); ax.set_axisbelow(True); ax.set_ylim(.3, 1.03); ax.tick_params(length=2)
    axs[0].set_ylabel("MCC (mean ± SD, 5 folds)", fontsize=7.5); h, l = axs[0].get_legend_handles_labels(); f.legend(h, l, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(.52, -.09)); save("fig2")
def roc():
    f, axs = plt.subplots(2, 2, figsize=(W, 3.6)); f.subplots_adjust(wspace=.3, hspace=.62); axs = axs.ravel(); out = []
    for ax, ds in zip(axs, DS):
        X, y, _ = E.DATA[ds]
        for a, c, ls in zip(E.ALGOS, C, ["-", "--", "-", "-", ":"]):
            s = np.zeros(len(y)); 
            for tr, te in E.folds(ds):
                p = E.pipe(ds, a).fit(X.iloc[tr], y.iloc[tr]); v = E.score(p, X.iloc[te]); s[te] = pd.Series(v).rank(pct=True).values
            fp, tp, _ = roc_curve(y, s); ax.plot(fp, tp, color=c, lw=1.1, ls=ls, label={"Logistic Regression":"Logistic regression","Decision Tree":"Decision tree","Random Forest":"Random forest","Gradient Boosting":"Gradient boosting"}.get(a, a)); out.append((ds, a, roc_auc_score(y, s)))
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=.6, ls=(0, (2, 2))); ax.set_title(ds, fontsize=8); ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1]); ax.tick_params(length=2)
        ax.set_xlabel("False positive rate", fontsize=7); ax.set_ylabel("True positive rate", fontsize=7)
    axs[3].axis("off"); h, l = axs[0].get_legend_handles_labels(); axs[3].legend(h, l, loc="center", fontsize=7.5); save("fig3"); print(out)
def bees(ds, n):
    v, S = pickle.load(open(R+"shap.pkl", "rb"))[ds]; plt.figure()
    shap.summary_plot(v, S, show=False, max_display=12, plot_size=(W*1.5, 3.9), color_bar=True); ax = plt.gcf().axes[0]
    ax.tick_params(labelsize=10); ax.set_xlabel("SHAP value (positive pushes towards the attack class)", fontsize=10); plt.gcf().axes[1].tick_params(labelsize=9); plt.gcf().axes[1].set_ylabel("Feature value", fontsize=10)
    for t in ax.get_yticklabels(): t.set_color("#c4500f" if t.get_text().startswith("ap_") else INK)
    save(n)
def three():
    I = pd.read_csv(R+"importance.csv"); f, axs = plt.subplots(3, 1, figsize=(W, 5.2)); f.subplots_adjust(hspace=.42)
    for ax, ds in zip(axs, DS):
        g = I[I.dataset == ds].groupby("feature")[["rank_SHAP", "rank_impurity", "rank_permutation"]].mean().sort_values("rank_SHAP").head(8); y = np.arange(8)[::-1]
        ax.hlines(y, g.min(axis=1), g.max(axis=1), color=GR, lw=1.5, zorder=1)
        for c, col, m, l, dy in [("rank_SHAP", C[0], "o", "SHAP", 0), ("rank_impurity", C[1], "s", "Impurity", 0), ("rank_permutation", C[2], "^", "Permutation", 0)]:
            ax.scatter(g[c], y, s=22, color=col, marker=m, label=l, zorder=3, edgecolor="white", lw=.5)
        ax.set_yticks(y, g.index, fontsize=7); ax.set_title(ds, fontsize=8); ax.set_xlim(left=0); ax.tick_params(length=2)
        for t in ax.get_yticklabels(): t.set_color("#c4500f" if t.get_text().startswith("ap_") else INK)
    axs[-1].set_xlabel("Mean importance rank over five folds (1 = most important)", fontsize=7.5); h, l = axs[0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="lower center", fontsize=7.5, bbox_to_anchor=(.45, -.005)); save("fig6")
def ranks():
    I = pd.read_csv(R+"importance.csv"); I = I[I.family == "proxy"]; f, axs = plt.subplots(3, 1, figsize=(W, 2.75), sharex=True, gridspec_kw=dict(height_ratios=[6, 4, 5], hspace=.12)); N = {"NSL-KDD": 127, "Phishing": 23, "Spambase": 66}
    for ax, ds in zip(axs, DS):
        g = I[I.dataset == ds].groupby("feature").rank_SHAP.agg(["mean", "std"]).sort_values("mean"); y = np.arange(len(g))[::-1]
        ax.errorbar(g["mean"], y, xerr=g["std"], fmt="o", ms=4, color=C[0], lw=1); ax.set_yticks(y, g.index, fontsize=7); ax.set_ylim(-.6, len(g)-.4); ax.grid(axis="x", color=GR, lw=.5); ax.set_axisbelow(True); ax.tick_params(length=2)
        ax.text(1.0, .8, f"{ds} ({N[ds]} features)", transform=ax.transAxes, ha="right", bbox=dict(fc="white", ec="none", pad=1), fontsize=7, color=INK2)
    axs[-1].set_xlabel("SHAP rank, mean ± SD over five folds (1 = most important)", fontsize=7.5); axs[-1].set_xlim(0, 68); save("fig7")
def origin():
    U = pd.read_csv(R+"origin_univariate.csv"); U = U[U["view"] == "full text"]; fs = ["ap_urgency_chars", "ap_template_density", "ap_capital_volume", "ap_capital_burst", "ap_composite"]
    f, ax = plt.subplots(figsize=(W, 1.95)); y = np.arange(5)[::-1]
    for it, c, m, d, l in [("phishing", C[0], "o", .14, "Phishing messages"), ("legit", C[1], "s", -.14, "Legitimate messages")]:
        g = U[U.intent == it].set_index("feature").loc[fs]; ax.errorbar(g.auc, y+d, xerr=[g.auc-g.lo, g.hi-g.auc], fmt=m, ms=4, color=c, lw=1, label=l)
    ax.axvline(.5, color=INK2, lw=.7, ls=(0, (3, 2))); ax.set_yticks(y, fs, fontsize=7); ax.set_xlim(0, 1); ax.set_ylim(-.5, 5.1); ax.tick_params(length=2); ax.grid(axis="x", color=GR, lw=.4); ax.set_axisbelow(True)
    ax.text(.485, 4.72, "higher in human-written", ha="right", fontsize=6.8, color=INK2); ax.text(.515, 4.72, "higher in LLM-written", fontsize=6.8, color=INK2)
    ax.set_xlabel("AUC for separating LLM- from human-written e-mail", fontsize=7.5); f.legend(loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(.5, -.16)); save("fig8")
if __name__ == "__main__":
    pipeline(); mcc(); roc(); bees("Spambase", "fig4"); bees("NSL-KDD", "fig5"); three(); ranks(); origin()
