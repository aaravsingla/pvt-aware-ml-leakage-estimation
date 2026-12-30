"""OFF-state Ig / Is sensitivity of the gate leakage (spec method). Usage: python off_state_sensitivity.py <share_root>
(share_root contains leakage_ml/). Prints the change in gate leakage when OFF-device Ig is zeroed / x100 and OFF Is is x1.5."""
import sys, warnings, importlib; warnings.filterwarnings("ignore")
W=sys.argv[1]; sys.path.insert(0,W+"/leakage_ml")
import numpy as np, pandas as pd
import config as C
gm=importlib.import_module("05_gate_ml")
sp=pd.read_csv(C.RESULT_DIR/"gate_spice.csv",dtype={"combo":str})
volts=gm.spice_volts(sp)
inst=gm.instances(sp,volts)
cur=gm.predict_ml(inst)
base=gm.combine(sp,inst,cur)["leak_ml_tellegen"]
def err(x): return np.abs(x.to_numpy()/sp.leak_spice.to_numpy()-1)
print("baseline spec-method: median %.4f%% mean %.4f%% max %.3f%%"%(np.median(err(base))*100,err(base).mean()*100,err(base).max()*100))
off=inst["case"].str.endswith("_off")
# (a) zero OFF-device Ig
c2=cur.copy(); c2.loc[off,"ig"]=0.0
a=gm.combine(sp,inst,c2)["leak_ml_tellegen"]
print("OFF Ig set to 0:   max |change| vs baseline = %.3e relative ; err median %.4f%% mean %.4f%%"%(np.max(np.abs(a/base-1)),np.median(err(a))*100,err(a).mean()*100))
# (b) OFF Ig x100 (a 9900% error)
c3=cur.copy(); c3.loc[off,"ig"]*=100
b=gm.combine(sp,inst,c3)["leak_ml_tellegen"]
print("OFF Ig x100:       max |change| = %.3e"%np.max(np.abs(b/base-1)))
# (c) OFF Ig/Is share: sum |Vg-Vs|*|Ig|/VDD over OFF devices relative to SPICE leakage
vgs=(inst.vg_node-inst.vs).abs()
share=(vgs*cur.ig.abs()/inst.vdd)[off].groupby(inst.row[off]).sum()/sp.leak_spice.reindex(share_idx:=None) if False else None
t=(vgs*cur.ig.abs()/inst.vdd)[off].groupby(inst.row[off]).sum()
print("OFF-device Ig power term / SPICE leakage: max %.3e median %.3e"%((t/sp.leak_spice.loc[t.index]).max(),(t/sp.leak_spice.loc[t.index]).median()))
print("OFF-device |Ig| (pred) max %.3e A ; gate leakage min %.3e A"%(cur.ig[off].abs().max(),sp.leak_spice.min()))
# (d) perturb OFF Is by +-50% : leak changes?  (Is not used in Tellegen)
c4=cur.copy(); c4.loc[off,"is"]*=1.5
d=gm.combine(sp,inst,c4)["leak_ml_tellegen"]; print("OFF Is x1.5: max |change| in leakage = %.3e"%np.max(np.abs(d/base-1)))
# (e) what do OFF Id errors do? true vs predicted share of leakage by term type
for lab,mask in (("OFF devices",off),("ON devices",~off)):
    pw=(-(inst.vd-inst.vs)*cur.id-(inst.vg_node-inst.vs)*cur.ig)[mask].groupby(inst.row[mask]).sum()/inst.vdd[mask].groupby(inst.row[mask]).first()
    print(lab,"Id+Ig power term share of leakage: median %.3f"%(pw/sp.leak_spice.loc[pw.index]).median())
