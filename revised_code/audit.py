"""Dataset audit: counts, missing values, duplicates, class and attack-type mix."""
import sys, json, numpy as np, pandas as pd
from scipy.stats import chisquare
from features import *
FAM={**{k:"DoS" for k in "back land neptune pod smurf teardrop apache2 udpstorm processtable worm mailbomb".split()},
 **{k:"Probe" for k in "satan ipsweep nmap portsweep mscan saint".split()},
 **{k:"R2L" for k in "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop snmpguess snmpgetattack httptunnel sendmail named".split()},
 **{k:"U2R" for k in "buffer_overflow loadmodule rootkit perl sqlattack xterm ps".split()},"normal":"Normal"}
if __name__=="__main__":
    D=sys.argv[1]; T=sys.argv[2]
    out={}
    Xa,ya,la=load_nsl(f"{D}/nsl_train.csv"); Xs,ys,ls=load_nsl(f"{D}/nsl_train.csv",10000); Xt,yt,lt=load_nsl(T)
    for n,X,y,l in [("full",Xa,ya,la),("sample",Xs,ys,ls),("test+",Xt,yt,lt)]:
        f=l.map(FAM); assert f.notna().all(), l[f.isna()].unique()
        print(n,len(X),"attack%",round(100*y.mean(),2),"missing",int(X.isna().sum().sum()),"dups",int(pd.concat([X,l],axis=1).duplicated().sum()),"dup ignoring label",int(X.duplicated().sum()))
        print((f.value_counts()).to_dict(),(100*f.value_counts(normalize=True)).round(2).to_dict(),"types",l.nunique()-1)
    pa=la.value_counts(normalize=True); print("absent from sample:",{k:int((la==k).sum()) for k in pa.index if k not in set(ls)})
    big=pa[pa*10000>=5].index; o=ls.value_counts().reindex(big).fillna(0); e=pa[big]*10000
    o=np.r_[o.values,10000-o.sum()]; e=np.r_[e.values,10000-e.sum()]
    print("chi2 types",chisquare(o,e), "max abs diff pp", round(100*(ls.value_counts(normalize=True).reindex(pa.index).fillna(0)-pa).abs().max(),2))
    print("novel test types", sorted(set(lt)-set(la)), int(lt.isin(set(lt)-set(la)).sum()))
    for n,(X,y,_) in [("phish",load_phish(f"{D}/phishing.csv")),("spam",load_spam(f"{D}/spambase.csv"))]:
        Z=X.copy(); Z["y"]=y
        g=Z.groupby(list(X.columns)).y
        conf=g.nunique(); nuniq=len(conf)
        print(n,X.shape,"pos",int(y.sum()),"neg",int((1-y).sum()),round(100*y.mean(),2),"missing",int(X.isna().sum().sum()),"exact dup (X,y)",int(Z.duplicated().sum()),"unique X",nuniq,"X with both labels",int((conf>1).sum()),"rows in conflicting vectors",int(g.transform("nunique").gt(1).sum()))
        print("  unique after dedupe class",Z.drop_duplicates().y.value_counts().to_dict())
    X,y,_=load_phish(f"{D}/phishing.csv")
    print(pd.DataFrame({"legit":X[y==0].mean(),"phish":X[y==1].mean()}).round(3).to_string()); print(X.nunique().to_dict())
    print("Domain dup", _.duplicated().sum())
