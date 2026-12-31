import numpy as np, pandas as pd
from scipy import stats
R="results/"
P=pd.read_csv(R+"protocols.csv"); G=pd.read_csv(R+"grouped.csv"); A=pd.read_csv(R+"ablation.csv")
pd.set_option("display.width",250)
if __name__=="__main__":
    print(P.groupby(["dataset","algorithm","protocol"])[["mcc","f1","auc","prec","rec","fpr"]].agg(["mean","std"]).round(3).to_string())
    print(pd.read_csv(R+"overlap.csv"))
    print("GROUPED"); print(G.groupby(["dataset","algorithm"])[["mcc","f1","auc"]].agg(["mean","std"]).round(3).to_string())
def nb(d,k=5):
    n=len(d); m=d.mean(); s=d.var(ddof=1); se=np.sqrt(s*(1/n+1/(k-1))); 
    if se==0: return m,m,m,1.0
    t=m/se; c=stats.t.ppf(.975,n-1)*se; return m,m-c,m+c,2*stats.t.sf(abs(t),n-1)
def holm(p):
    p=np.asarray(p);o=np.argsort(p);q=np.empty(len(p));m=0
    for i,k in enumerate(o): m=max(m,min(1,(len(p)-i)*p[k]));q[k]=m
    return q
def comp(d,key,pairs):
    r=[]
    for ds in ["NSL-KDD","Phishing","Spambase"]:
        w=d[d.dataset==ds].pivot(index="rep",columns=key,values="mcc")
        for a,b in pairs: 
            m,l,h,p=nb(w[a]-w[b]); r.append(dict(dataset=ds,comparison=f"{a}-{b}",A=w[a].mean(),B=w[b].mean(),diff=m,lo=l,hi=h,p=p))
    r=pd.DataFrame(r); r["p_holm"]=holm(r.p); return r
if __name__=="__main__":
    c=comp(A,"config",[("eng","raw"),("full","eng"),("full","raw"),("raw+ap","raw")]); c.to_csv(R+"ablation_tests.csv",index=False)
    print(A.groupby(["dataset","config"]).mcc.agg(["mean","std"]).round(4)); print(c.round(4).to_string())
    import os
    if os.path.exists(R+"aggregation.csv"):
        B=pd.concat([pd.read_csv(R+"aggregation.csv"),A[A.config=="full"]]); c=comp(B,"agg",[(g,"zsum") for g in ("none","rank","max","pca","lr","count")]); c.to_csv(R+"agg_tests.csv",index=False); print(c.round(4).to_string())
        C=pd.read_csv(R+"composite_auc.csv"); print(C.groupby(["dataset","agg"]).auc.agg(["mean","std"]).round(3).unstack(0))
    if os.path.exists(R+"nsl_full.csv"): N=pd.read_csv(R+"nsl_full.csv"); print(N.round(3).to_string()); print(N[N["eval"]=="full 5-fold"][["mcc","f1","auc"]].agg(["mean","std"]).round(4))
    # prevalence shift from 5-fold TPR/FPR of the best model
    BEST={"NSL-KDD":"Random Forest","Phishing":"Random Forest","Spambase":"Gradient Boosting"}
    for ds,a in BEST.items():
        q=P[(P.dataset==ds)&(P.algorithm==a)&(P.protocol=="5-fold")]
        for pi in (None,.1,.01,.001):
            if pi is None: print(ds,"native prec",q.prec.mean().round(3),"mcc",q.mcc.mean().round(3),"tpr",q.tpr.mean().round(4),"fpr",q.fpr.mean().round(4)); continue
            t,f=q.tpr.mean(),q.fpr.mean(); TP,FN,FP,TN=pi*t,pi*(1-t),(1-pi)*f,(1-pi)*(1-f)
            print("  ",pi,"precision",round(TP/(TP+FP),3),"MCC",round((TP*TN-FP*FN)/np.sqrt((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN)),3),"false alarms per true alert",round(FP/TP,2))
