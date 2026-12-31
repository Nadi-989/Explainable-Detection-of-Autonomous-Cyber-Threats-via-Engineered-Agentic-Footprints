"""Feature construction for the revised study.

Every data-dependent quantity (one-hot vocabulary, z-score mean/SD, percentile
thresholds, PCA/logistic weights) is learned in fit() and only applied in
transform(). Used as the first step of a scikit-learn Pipeline, the builder is
therefore re-fitted on the training part of every split.
"""
import os
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression

EPS = 1e-6
NSL_COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes",
    "land","wrong_fragment","urgent","hot","num_failed_logins","logged_in",
    "num_compromised","root_shell","su_attempted","num_root","num_file_creations",
    "num_shells","num_access_files","num_outbound_cmds","is_host_login",
    "is_guest_login","count","srv_count","serror_rate","srv_serror_rate",
    "rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate",
    "srv_diff_host_rate","dst_host_count","dst_host_srv_count",
    "dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate",
    "dst_host_rerror_rate","dst_host_srv_rerror_rate","label"]
CATS = ["protocol_type", "service", "flag"]

# components of the composite (Eq. 10), per dataset
COMPONENTS = {
    "NSL-KDD":  ["ap_conn_intensity", "ap_priv_escalation", "ap_persistence",
                 "ap_service_fanout", "ap_burst_flag"],
    "Phishing": ["ap_bulk_url", "ap_page_forwarding", "ap_ui_suppression"],
    "Spambase": ["ap_capital_burst", "ap_template_density", "ap_urgency_chars"],
}
# constituents of every automation-proxy feature
CONSTITUENTS = {
    "ap_conn_intensity": ["count", "duration"],
    "ap_priv_escalation": ["root_shell", "su_attempted", "num_root"],
    "ap_persistence": ["num_file_creations", "num_shells", "num_compromised"],
    "ap_service_fanout": ["dst_host_count", "diff_srv_rate"],
    "ap_burst_flag": ["duration", "count"],
    "ap_bulk_url": ["Domain_Age", "Prefix/Suffix", "TinyURL", "Redirection", "Have_At"],
    "ap_page_forwarding": ["iFrame", "Web_Forwards", "Redirection"],
    "ap_ui_suppression": ["Right_Click", "Mouse_Over"],
    "ap_capital_burst": ["capital_run_length_longest", "capital_run_length_average"],
    "ap_capital_volume": ["capital_run_length_total"],
    "ap_template_density": ["word_freq_free","word_freq_money","word_freq_credit",
        "word_freq_business","word_freq_000","word_freq_order","word_freq_receive"],
    "ap_urgency_chars": ["char_freq_%21", "char_freq_%24"],
}

# ---------------------------------------------------------------- stateless
def nsl_eng(X):
    X["bytes_ratio"] = X.src_bytes / (X.dst_bytes + EPS)
    X["total_bytes"] = X.src_bytes + X.dst_bytes
    X["log_src_bytes"] = np.log1p(X.src_bytes); X["log_dst_bytes"] = np.log1p(X.dst_bytes)
    X["error_rate_sum"] = X.serror_rate + X.rerror_rate
    X["srv_diversity"] = X.srv_count / (X["count"] + EPS)
    X["high_error_flag"] = (X.error_rate_sum > 0.5).astype(float)
def nsl_ap(X):
    X["ap_conn_intensity"] = X["count"] / (X.duration + 1.0)
    X["ap_priv_escalation"] = X.root_shell + X.su_attempted + (X.num_root > 0).astype(float)
    X["ap_persistence"] = X.num_file_creations + X.num_shells + X.num_compromised
    X["ap_service_fanout"] = X.dst_host_count * X.diff_srv_rate
    X["ap_burst_flag"] = ((X.duration < 1) & (X["count"] > 20)).astype(float)
def ph_eng(X):
    X["depth_per_length"] = X.URL_Depth / (X.URL_Length + 1)
    X["risk_flag_sum"] = X[["Have_IP","Have_At","Redirection","Prefix/Suffix","TinyURL",
                            "iFrame","Mouse_Over","Right_Click","Web_Forwards"]].sum(axis=1)
    X["https_age_risk"] = X.https_Domain * X.Domain_Age
def ph_ap(X):
    # Domain_Age == 1 already means "young or unknown" in the source encoding
    X["ap_bulk_url"] = X.Domain_Age + X[["Prefix/Suffix","TinyURL","Redirection","Have_At"]].sum(axis=1)
    X["ap_page_forwarding"] = X[["iFrame","Web_Forwards","Redirection"]].sum(axis=1)
    X["ap_ui_suppression"] = X[["Right_Click","Mouse_Over"]].sum(axis=1)
def sp_eng(X):
    X["word_freq_total"] = X.filter(regex="^word_freq").sum(axis=1)
    X["char_freq_total"] = X.filter(regex="^char_freq").sum(axis=1)
    X["cap_run_ratio"] = X.capital_run_length_average / (X.capital_run_length_total + EPS)
    X["spammy_words"] = X[["word_freq_free","word_freq_money","word_freq_credit",
                           "word_freq_business","word_freq_000"]].sum(axis=1)
def sp_ap(X):
    X["ap_capital_burst"] = X.capital_run_length_longest / (X.capital_run_length_average + EPS)
    X["ap_capital_volume"] = np.log1p(X.capital_run_length_total)
    X["ap_template_density"] = X[CONSTITUENTS["ap_template_density"]].sum(axis=1)
    X["ap_urgency_chars"] = X["char_freq_%21"] + X["char_freq_%24"]
STEPS = {"NSL-KDD": (nsl_eng, nsl_ap), "Phishing": (ph_eng, ph_ap), "Spambase": (sp_eng, sp_ap)}

# ---------------------------------------------------------------- stateful
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """config: raw | eng | full | raw+ap ; agg: composite rule used with 'full'."""
    def __init__(self, dataset="NSL-KDD", config="full", agg="zsum"):
        self.dataset, self.config, self.agg = dataset, config, agg

    def _base(self, X):
        X = X.copy()
        if self.dataset == "NSL-KDD":
            num = X.drop(columns=CATS).astype(float)
            oh = {f"{c}_{v}": (X[c].values == v).astype(float)
                  for c in CATS for v in self.vocab_[c][1:]}
            X = pd.concat([num, pd.DataFrame(oh, index=X.index)], axis=1)
        else:
            X = X.astype(float)
        eng, ap = STEPS[self.dataset]
        if self.config in ("eng", "full"): eng(X)
        if self.config in ("full", "raw+ap"): ap(X)
        return X.copy()

    def fit(self, X, y=None):
        if self.dataset == "NSL-KDD":
            self.vocab_ = {c: sorted(X[c].unique()) for c in CATS}
        if self.config in ("full", "raw+ap") and self.agg != "none":
            B = self._base(X); C = B[COMPONENTS[self.dataset]]
            self.mu_, self.sd_ = C.mean(), C.std()
            Z = (C - self.mu_) / (self.sd_ + EPS)
            self.sorted_ = {c: np.sort(C[c].values) for c in C}
            if self.agg == "pca":
                w = np.linalg.eigh(np.cov(Z.values.T))[1][:, -1]
                self.w_ = w * np.sign(w.sum() or 1)
            if self.agg == "lr":
                self.w_ = LogisticRegression(max_iter=2000).fit(Z, y).coef_[0]
            if self.agg == "count":
                self.q90_ = C.quantile(0.9)
        self.names_ = list(self.transform(X.iloc[:5]).columns)
        return self

    def composite(self, C):
        Z = (C - self.mu_) / (self.sd_ + EPS)
        if self.agg == "zsum": return Z.sum(axis=1)
        if self.agg == "max":  return Z.max(axis=1)
        if self.agg == "rank":
            return sum(pd.Series((np.searchsorted(self.sorted_[c], C[c].values, "left")
                       + np.searchsorted(self.sorted_[c], C[c].values, "right"))
                       / (2 * len(self.sorted_[c])), index=C.index) for c in C) / C.shape[1]
        if self.agg in ("pca", "lr"): return Z @ self.w_
        if self.agg == "count": return (C > self.q90_).sum(axis=1).astype(float)
        raise ValueError(self.agg)

    def transform(self, X):
        B = self._base(X)
        if self.config in ("full", "raw+ap") and self.agg != "none":
            B["ap_composite"] = self.composite(B[COMPONENTS[self.dataset]])
        return B

# ---------------------------------------------------------------- loaders
def load_nsl(path, n=None):
    df = pd.read_csv(path, header=None)
    df = df.iloc[:, :42]; df.columns = NSL_COLS
    if n: df = df.sample(n, random_state=0)
    lab = df.pop("label")
    return df, (lab != "normal").astype(int), lab
def load_phish(path):
    df = pd.read_csv(path)
    return df.drop(columns=["Domain", "Label"]), df.Label.astype(int), df.Domain
def load_spam(path):
    df = pd.read_csv(path); df.columns = [c.strip().strip('"') for c in df.columns]
    return df.drop(columns=["class"]), df["class"].astype(int), None
