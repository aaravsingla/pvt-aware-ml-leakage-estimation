"""Learning curve of one MLP (the project architecture) on the train split, evaluated on the uniform test set.
Usage: python learning_curve.py <share_root> <case> <targets,comma> <sizes,comma>   e.g. ... nmos_off ig,is 2625,5250,10500"""
import sys, warnings, time; warnings.filterwarnings("ignore")
W=sys.argv[1]; sys.path.insert(0,W+"/leakage_ml")
import numpy as np, pandas as pd
import config as C, features as F, ml_models as M
case=sys.argv[2]; targets=sys.argv[3].split(","); sizes=[int(s) for s in sys.argv[4].split(",")]
parts=[F.load_case(case,b) for b in (False,True)]
sp=[F.split_indices(len(p)) for p in parts]
tr=pd.concat([p.iloc[s[0]] for p,s in zip(parts,sp)]).reset_index(drop=True)
va=pd.concat([p.iloc[s[1]] for p,s in zip(parts,sp)]).reset_index(drop=True)
te=parts[0].iloc[sp[0][2]].reset_index(drop=True)
Xte=F.make_features(te)
print("train rows",len(tr),"val",len(va),"test(uniform)",len(te),flush=True)
for t in targets:
    for n in sizes:
        t0=time.time()
        sub=tr.sample(n=min(n,len(tr)),random_state=0).reset_index(drop=True)
        y=sub[t].to_numpy()
        tf=F.TargetTransform(y,sub,scaled=True) if t in F.SCALED_TARGETS else F.TargetTransform(y)
        m=M.make_model("MLP").fit(F.make_features(sub),tf.fwd(y,sub))
        e=F.rel_err(tf.inv(m.predict(Xte),te),te[t].to_numpy())
        print(f"{case} {t} n={n:6d} med {np.median(e)*100:6.2f}%  p95 {np.percentile(e,95)*100:7.2f}%  ({time.time()-t0:.0f}s)",flush=True)
