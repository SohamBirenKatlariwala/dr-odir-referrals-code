"""Analyses added after the internal review of 2026-11-29.

Writes results/review_extras.csv (per-seed RDs and seed-and-patient bootstrap CIs per group) and
results/review_extras.json (attributable excess, resolution-standardized RD, fellow-eye DR shares, reference-only
ODIR specificity, age-band RDs). Uses the same scores, thresholds and labels as p8_analysis.py.
Usage: python p8_review_extras.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)

HERE = Path(__file__).resolve().parent; RES = HERE / "results"
ODIR = (DATA / "ODIR5K_kaggle/extracted/ODIR-5K/ODIR-5K/Training Images")
SEEDS = (0, 1, 2); B = 2000
rng = np.random.default_rng(2027)

OP = pd.read_csv(RES / "operating_points.csv"); T = OP.threshold_f.values
E = pd.read_csv(RES / "odir_eyes.csv")
for s in SEEDS:
    z = np.load(HERE / f"p8_s{s}_download/p8/p8_s{s}.npz", allow_pickle=True); od = z["dataset"] == "odir"
    E = E.merge(pd.DataFrame({"image": z["image"][od], f"f{s}": z["f"][od]}), on="image", how="left")
for _, r in pd.read_csv(RES / "nan_rescore.csv").iterrows():
    E.loc[E.image == r.image, f"f{r.seed}"] = r.f_local_fp32
FL = np.stack([E[f"f{s}"].values >= T[i] for i, s in enumerate(SEEDS)], 1).astype(float)
CP = [c for c in E.columns if c.startswith("cp_")]
pid = pd.factorize(E.patient)[0]; P = pid.max() + 1
W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(B)]).astype(np.float32)
SEL = rng.integers(0, 3, B)  # seed drawn per bootstrap replicate (seed-and-patient bootstrap)
drfree = (E.dr_status == "none").values; ref = E.reference.values


def per_patient(mask, k):
    return (np.bincount(pid[mask], weights=FL[mask, k], minlength=P), np.bincount(pid[mask], minlength=P).astype(float))


def rd_stats(g):
    pts, boots = [], []
    for k in range(3):
        ng, dg = per_patient(g, k); nr, dr = per_patient(ref, k)
        pts.append(ng.sum() / dg.sum() - nr.sum() / dr.sum())
        boots.append((W @ ng) / (W @ dg) - (W @ nr) / (W @ dr))
    boots = np.stack(boots)  # (3, B)
    hier = boots[SEL, np.arange(B)]
    return pts, np.percentile(hier, [2.5, 97.5])


rows = []
for c in ["any"] + CP:
    g = drfree & (E.any_copath.values if c == "any" else E[c].values)
    pts, hci = rd_stats(g)
    rows.append({"group": "Any co-pathology" if c == "any" else c, "rd_s0": pts[0], "rd_s1": pts[1], "rd_s2": pts[2],
                 "rd_mean": np.mean(pts), "rd_seedpat_lo": hci[0], "rd_seedpat_hi": hci[1]})
X = pd.DataFrame(rows); X.to_csv(RES / "review_extras.csv", index=False)

out = {}
# attributable excess among "no DR keyword, other disease" patients (per 1,000 attendees)
C = pd.read_csv(RES / "composition_main.csv").set_index("category")
oth, non = C.loc["No DR keyword, other disease"], C.loc["No DR keyword, no disease"]
excess = (oth.share_of_category_referred - non.share_of_category_referred) * oth.attendees_per_1000
out["excess_per_1000"] = excess
out["false_referrals_per_1000"] = oth.referred_per_1000 + non.referred_per_1000
out["excess_share_of_false"] = excess / out["false_referrals_per_1000"]

# resolution-standardized RD (camera proxy): reference rate re-weighted to the resolution mix of co-pathology eyes
E["res"] = [("%dx%d" % Image.open(ODIR / n).size) for n in E.image]
top = E.res.value_counts().index[:6]; E["res_s"] = np.where(E.res.isin(top), E.res, "other")
g = drfree & E.any_copath.values; fm = FL.mean(1)
strata = []
for s_, sub in E.groupby("res_s"):
    gm = g & (E.res_s == s_).values; rm = ref & (E.res_s == s_).values
    strata.append({"res": s_, "ref_eyes": int(rm.sum()), "ref_rate": fm[rm].mean(), "cp_eyes": int(gm.sum()),
                   "cp_rate": fm[gm].mean()})
S = pd.DataFrame(strata); S["rd"] = S.cp_rate - S.ref_rate; S.to_csv(RES / "resolution_strata.csv", index=False)
w = S.cp_eyes / S.cp_eyes.sum()
out["rd_crude"] = fm[g].mean() - fm[ref].mean()
out["rd_resolution_std"] = float((w * S.cp_rate).sum() - (w * S.ref_rate).sum())
out["ref_rate_by_res_min_max"] = [float(S.ref_rate.min()), float(S.ref_rate.max())]
out["rd_by_res_min_max"] = [float(S.rd.min()), float(S.rd.max())]

# fellow-eye DR keyword shares
fel = E.groupby("patient").dr_status.apply(lambda s: (s != "none").values)
E["fellow_dr"] = [(E.loc[(E.patient == p) & (E.eye != e), "dr_status"] != "none").any() for p, e in zip(E.patient, E.eye)]
out["fellow_dr_share_copath"] = float(E.fellow_dr[g].mean()); out["fellow_dr_share_ref"] = float(E.fellow_dr[ref].mean())

# ODIR specificity on reference eyes only (seed mean)
out["odir_spec_reference_only"] = float(1 - fm[ref].mean())
AG = pd.read_csv(RES / "age_gradient.csv")
r_ = AG[AG.group.str.startswith("Reference")].rate.values; c_ = AG[AG.group == "Any co-pathology"].rate.values
out["rd_by_age_band"] = (c_ - r_).round(4).tolist()
(RES / "review_extras.json").write_text(json.dumps(out, indent=1, default=float))
pd.set_option("display.width", 200)
print((X.set_index("group") * 100).round(1)); print(S.round(3)); print(json.dumps(out, indent=1, default=float))
