"""Revision (sensitivity analysis, added after the primary analysis): local recalibration of the threshold.

The primary analysis fixes the threshold on DDR, so the DDR-to-ODIR shift raises every referral rate. Here 30% of
ODIR patients (random, seed 2026; both eyes together) form a calibration part and the threshold is refitted on it, per
seed, in two ways: (a) sensitivity 0.90 for referable DR (dr_stage >= 2) eyes, as on DDR; (b) specificity 0.95 in
normal-fundus eyes, the DDR-validation specificity. Rates, risk differences against normal-fundus eyes and ratios are
then computed on the other 70% only, with a 2,000-resample patient bootstrap (seed mean).
Output: results/local_recal.csv, results/local_recal.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; RES = HERE / "results"; SEEDS = (0, 1, 2); B = 2000
E = pd.read_csv(RES / "odir_eyes.csv")
Z = [np.load(HERE / f"p8_s{s}_download/p8/p8_s{s}.npz", allow_pickle=True) for s in SEEDS]
for s, z in zip(SEEDS, Z):
    od = z["dataset"] == "odir"
    E = E.merge(pd.DataFrame({"image": z["image"][od], f"f{s}": z["f"][od]}), on="image", how="left")
for _, r in pd.read_csv(RES / "nan_rescore.csv").iterrows():
    E.loc[E.image == r.image, f"f{r.seed}"] = r.f_local_fp32
assert E[[f"f{s}" for s in SEEDS]].notna().all().all()
OP = pd.read_csv(RES / "operating_points.csv"); T_ddr = OP.threshold_f.values
rng = np.random.default_rng(2026)
pts = E.patient.unique(); cal_p = set(rng.choice(pts, int(round(0.3 * len(pts))), replace=False))
cal = E.patient.isin(cal_p).values; ev = ~cal
GNAME = {"cp_amd": "AMD", "cp_drusen": "Drusen", "cp_hypertensive_retinopathy": "Hypertensive retinopathy",
         "cp_retinal_vascular_occlusion": "Retinal vascular occlusion", "cp_myopic_fundus": "Myopic fundus",
         "cp_glaucoma_incl_suspected": "Glaucoma (incl. suspected)", "cp_epiretinal_membrane": "Epiretinal membrane",
         "cp_laser_scars": "Laser scars", "cp_cataract_media_opacity": "Cataract / media opacity",
         "cp_vitreous_degeneration": "Vitreous degeneration", "cp_myelinated_nerve_fibres": "Myelinated nerve fibres",
         "cp_other_fundus_finding": "Other fundus finding"}
staged_ref = (E.dr_status == "staged").values & (E.dr_stage.fillna(-1).values >= 2)
normal = E.reference.values; drfree = (E.dr_status == "none").values
TH = {"DDR (primary)": T_ddr}
TH["ODIR, sensitivity 0.90"] = np.array([np.sort(E[f"f{s}"].values[cal & staged_ref])[int(np.floor(0.10 * (cal & staged_ref).sum()))] for s in SEEDS])
TH["ODIR, specificity 0.95"] = np.array([np.quantile(E[f"f{s}"].values[cal & normal], 0.95) for s in SEEDS])
pid = pd.factorize(E.patient)[0]; P = pid.max() + 1
W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(B)]).astype(np.float32)
def rate(mask, fl):
    den = np.bincount(pid[mask], minlength=P).astype(np.float32); bd = W @ den
    nums = [np.bincount(pid[mask], weights=fl[mask, k], minlength=P) for k in range(fl.shape[1])]
    return np.mean([n.sum() / den.sum() for n in nums]), np.mean([(W @ n) / bd for n in nums], 0)
rows, out = [], {"calibration_patients": len(cal_p), "evaluation_eyes": int(ev.sum()),
                 "calibration_referable_eyes": int((cal & staged_ref).sum()), "calibration_normal_eyes": int((cal & normal).sum())}
for pol, T in TH.items():
    FL = np.stack([E[f"f{s}"].values >= T[i] for i, s in enumerate(SEEDS)], 1)
    r_pt, r_bt = rate(ev & normal, FL); s_pt, _ = rate(ev & staged_ref, FL)
    out[pol] = {"thresholds": T.round(3).tolist(), "eval_referral_rate_all_eyes": float(FL[ev].mean()),
                "eval_sens_referable_eyes": float(s_pt), "eval_normal_rate": float(r_pt)}
    for c in ["any"] + list(GNAME):
        g = ev & drfree & (E.any_copath.values if c == "any" else E[c].values)
        g_pt, g_bt = rate(g, FL); d = g_bt - r_bt
        rows.append({"policy": pol, "group": "Any co-pathology" if c == "any" else GNAME[c], "eyes": int(g.sum()),
                     "rate": g_pt, "normal_rate": r_pt, "rd": g_pt - r_pt, "rd_lo": np.percentile(d, 2.5),
                     "rd_hi": np.percentile(d, 97.5), "ratio": g_pt / r_pt})
D = pd.DataFrame(rows); D.to_csv(RES / "local_recal.csv", index=False)
(RES / "local_recal.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
print(D.pivot(index="group", columns="policy", values="rd").round(3).to_string())
print(D.pivot(index="group", columns="policy", values="ratio").round(2).to_string())
print(D[D.rd_lo <= 0][["policy", "group", "rd", "rd_lo", "rd_hi"]].round(3).to_string())
