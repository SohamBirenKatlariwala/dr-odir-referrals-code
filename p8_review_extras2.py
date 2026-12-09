"""Second batch of review additions.

m9: Bonferroni-adjusted (12 groups, 99.58%) patient-bootstrap and seed-and-patient intervals for every group RD.
m7: a stronger label-free reference: the same grader at a stricter threshold fixed on DDR validation only
    (specificity 0.99 for referable DR), compared per 1,000 ODIR attendees.
Writes results/bonferroni_rd.csv and results/strict_threshold_policy.csv. Usage: python p8_review_extras2.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; RES = HERE / "results"
SEEDS = (0, 1, 2); B = 2000; NG = 12; ALPHA = 0.05 / NG
rng = np.random.default_rng(2028)

Z = [np.load(HERE / f"p8_s{s}_download/p8/p8_s{s}.npz", allow_pickle=True) for s in SEEDS]
OP = pd.read_csv(RES / "operating_points.csv"); T = OP.threshold_f.values
E = pd.read_csv(RES / "odir_eyes.csv")
for s, z in zip(SEEDS, Z):
    od = z["dataset"] == "odir"
    E = E.merge(pd.DataFrame({"image": z["image"][od], f"f{s}": z["f"][od]}), on="image", how="left")
for _, r in pd.read_csv(RES / "nan_rescore.csv").iterrows():
    E.loc[E.image == r.image, f"f{r.seed}"] = r.f_local_fp32
CP = [c for c in E.columns if c.startswith("cp_")]
pid = pd.factorize(E.patient)[0]; P = pid.max() + 1
W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(B)]).astype(np.float32)
SEL = rng.integers(0, 3, B)
drfree = (E.dr_status == "none").values; ref = E.reference.values


def flags(thr):
    return np.stack([E[f"f{s}"].values >= thr[i] for i, s in enumerate(SEEDS)], 1).astype(float)


FL = flags(T)


def rd_boot(g):
    boots = []
    for k in range(3):
        ng = np.bincount(pid[g], weights=FL[g, k], minlength=P); dg = np.bincount(pid[g], minlength=P)
        nr = np.bincount(pid[ref], weights=FL[ref, k], minlength=P); dr = np.bincount(pid[ref], minlength=P)
        boots.append((W @ ng) / (W @ dg) - (W @ nr) / (W @ dr))
    boots = np.stack(boots)
    return boots.mean(0), boots[SEL, np.arange(B)]


q = [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)]
rows = []
for c in CP:
    g = drfree & E[c].values
    pat, hier = rd_boot(g)
    lo, hi = np.percentile(pat, q); hlo, hhi = np.percentile(hier, q)
    rows.append({"group": c, "bonf_patient_lo": lo, "bonf_patient_hi": hi, "bonf_seedpat_lo": hlo, "bonf_seedpat_hi": hhi,
                 "excludes0_patient": lo > 0 or hi < 0, "excludes0_seedpat": hlo > 0 or hhi < 0})
BF = pd.DataFrame(rows); BF.to_csv(RES / "bonferroni_rd.csv", index=False)

# stricter operating point fixed on DDR validation: specificity 0.99 for referable DR
T99, sens99 = [], []
for z in Z:
    va = (z["dataset"] == "ddr") & (z["split"] == "valid"); y = z["grade"][va] >= 2; f = z["f"][va]
    t = np.quantile(f[~y], 0.99); T99.append(t); sens99.append((f[y] >= t).mean())
te_sens = []
for z, t in zip(Z, T99):
    te = (z["dataset"] == "ddr") & (z["split"] == "test"); y = z["grade"][te] >= 2; f = z["f"][te]
    te_sens.append(((f[y] >= t).mean(), 1 - (f[~y] >= t).mean()))
F99 = flags(np.array(T99))
st = E.dr_stage.values
Pt = pd.DataFrame({"patient": E.patient, "ref_dr": np.nan_to_num(st, nan=-1) >= 2, "mild": np.nan_to_num(st, nan=-1) == 1,
                   "unst": np.isnan(st), "cp": E.any_copath.values & drfree})
for k in range(3): Pt[f"a{k}"] = FL[:, k] > 0; Pt[f"b{k}"] = F99[:, k] > 0
G = Pt.groupby("patient").any()
G["cat"] = np.select([G.ref_dr, G.unst, G.mild, G.cp], ["Referable DR", "DR, stage not recorded", "Mild DR only",
                     "No DR keyword, other disease"], "No DR keyword, no disease")
out = []
for pol, pre in (("Grader, DDR sensitivity 0.90", "a"), ("Grader, DDR specificity 0.99", "b")):
    row = {"policy": pol}
    R = np.stack([G[f"{pre}{k}"].values for k in range(3)], 1)
    row["referred_per_1000"] = 1000 * R.mean()
    for c in ["Referable DR", "Mild DR only", "DR, stage not recorded", "No DR keyword, other disease", "No DR keyword, no disease"]:
        m = (G.cat == c).values; row[c] = 1000 * R[m].sum(0).mean() / len(G)
    row["sens_referable_patients"] = R[(G.cat == "Referable DR").values].mean()
    out.append(row)
S = pd.DataFrame(out)
S["ddr_valid_sens"] = [0.90, float(np.mean(sens99))]
S["ddr_test_sens"] = [float(OP.ddr_test_sens.mean()), float(np.mean([a for a, _ in te_sens]))]
S["ddr_test_spec"] = [float(OP.ddr_test_spec.mean()), float(np.mean([b for _, b in te_sens]))]
# eye-level false-referral rates at the strict point
for nm, m in (("ref_rate", ref), ("copath_rate", drfree & E.any_copath.values)):
    S[nm] = [FL[m].mean(), F99[m].mean()]
S.to_csv(RES / "strict_threshold_policy.csv", index=False)
pd.set_option("display.width", 220)
print(BF.round(3).to_string()); print(S.round(3).T.to_string())
