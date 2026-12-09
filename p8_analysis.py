"""Analyses (pre-defined in the analysis plan).

Inputs: p8_s<seed>_download/p8/p8_s<seed>.npz (Kaggle scores: DDR valid/test, all 7,000 ODIR-5K training images),
results/odir_eyes.csv (p8_parse.py), results/jsiec_scores.csv (p8_score_local.py jsiec).
Operating point: per seed, the score threshold giving sensitivity 0.90 for referable DR (grade >= 2) on DDR validation.
No ODIR or JSIEC label is used to fit anything. Estimates are the mean over the 3 seeds; 95% CIs come from a patient
bootstrap (2,000 resamples of ODIR patients, both eyes kept together, the same resample used for every seed).
Usage: python p8_analysis.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SEEDS = (0, 1, 2); B = 2000; SENS = 0.90
BANDS = [(0, 50, "<50"), (50, 60, "50-59"), (60, 70, "60-69"), (70, 200, ">=70")]
rng = np.random.default_rng(2026)
H = {}  # headline numbers


def ci(a): return np.percentile(a, [2.5, 97.5])


# ------------------------------------------------------------------ scores and operating points
Z = [np.load(HERE / f"p8_s{s}_download/p8/p8_s{s}.npz", allow_pickle=True) for s in SEEDS]
op = []
for s, z in zip(SEEDS, Z):
    ddr = z["dataset"] == "ddr"; va = ddr & (z["split"] == "valid"); te = ddr & (z["split"] == "test")
    fr = np.sort(z["f"][va & (z["grade"] >= 2)]); t = fr[int(np.floor((1 - SENS) * len(fr)))]
    row = {"seed": s, "threshold_f": float(t), "cutpoints": " ".join(f"{c:.3f}" for c in z["cutpoints"])}
    for nm, m in (("ddr_valid", va), ("ddr_test", te)):
        y = z["grade"][m] >= 2; p = z["f"][m] >= t
        row[f"{nm}_sens"] = p[y].mean(); row[f"{nm}_spec"] = 1 - p[~y].mean(); row[f"{nm}_n"] = int(m.sum())
        row[f"{nm}_qwk"] = cohen_kappa_score(z["grade"][m], (z["f"][m][:, None] > z["cutpoints"]).sum(1), weights="quadratic")
        row[f"{nm}_auc"] = roc_auc_score(y, z["f"][m])
    op.append(row)
OP = pd.DataFrame(op); OP.to_csv(RES / "operating_points.csv", index=False)
T = OP.threshold_f.values

E = pd.read_csv(RES / "odir_eyes.csv")
for s, z in zip(SEEDS, Z):
    od = z["dataset"] == "odir"
    E = E.merge(pd.DataFrame({"image": z["image"][od], f"f{s}": z["f"][od]}), on="image", how="left")
for _, r in pd.read_csv(RES / "nan_rescore.csv").iterrows():  # fp16 overflow on Kaggle -> local fp32 score
    assert np.isnan(E.loc[E.image == r.image, f"f{r.seed}"]).all(); E.loc[E.image == r.image, f"f{r.seed}"] = r.f_local_fp32
assert E[[f"f{s}" for s in SEEDS]].notna().all().all(), "unscored ODIR eye"
FL = np.stack([E[f"f{s}"].values >= T[i] for i, s in enumerate(SEEDS)], 1)  # eye flagged as referable, per seed
CP = [c for c in E.columns if c.startswith("cp_")]
GNAME = {"cp_amd": "AMD", "cp_drusen": "Drusen", "cp_hypertensive_retinopathy": "Hypertensive retinopathy",
         "cp_retinal_vascular_occlusion": "Retinal vascular occlusion", "cp_myopic_fundus": "Myopic fundus",
         "cp_glaucoma_incl_suspected": "Glaucoma (incl. suspected)", "cp_epiretinal_membrane": "Epiretinal membrane",
         "cp_laser_scars": "Laser scars", "cp_cataract_media_opacity": "Cataract / media opacity",
         "cp_vitreous_degeneration": "Vitreous degeneration", "cp_myelinated_nerve_fibres": "Myelinated nerve fibres",
         "cp_other_fundus_finding": "Other fundus finding"}
pid = pd.factorize(E.patient)[0]; P = pid.max() + 1
W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(B)]).astype(np.float32)  # (B, P)
age_band = np.select([(E.age >= lo) & (E.age < hi) for lo, hi, _ in BANDS], range(len(BANDS)))


def eye_rate(mask, fl=FL):
    """Seed-mean eye-level referral rate in `mask`: point, bootstrap array (B,), per-seed points."""
    den = np.bincount(pid[mask], minlength=P).astype(np.float32)
    nums = [np.bincount(pid[mask], weights=fl[mask, k], minlength=P) for k in range(fl.shape[1])]
    pts = np.array([n.sum() / den.sum() for n in nums])
    bd = W @ den
    boot = np.mean([(W @ n) / bd for n in nums], 0)
    return pts.mean(), boot, pts


def std_ref_rate(gmask, rmask, fl=FL):
    """Reference rate directly standardised to the age-band mix of group eyes (weights re-drawn in each resample)."""
    pt, bt = 0.0, np.zeros(B)
    gden = W @ np.bincount(pid[gmask], minlength=P)
    gn = gmask.sum()
    for j in range(len(BANDS)):
        gm = gmask & (age_band == j); rm = rmask & (age_band == j)
        if gm.sum() == 0: continue
        if rm.sum() == 0: raise ValueError("empty reference band")
        r_pt, r_bt, _ = eye_rate(rm, fl)
        wj_b = (W @ np.bincount(pid[gm], minlength=P)) / gden
        pt += gm.sum() / gn * r_pt; bt += wj_b * np.nan_to_num(r_bt)
    return pt, bt


def primary(E_, fl, ref_mask, drfree, tag):
    rows = []
    r_pt, r_bt, r_ps = eye_rate(ref_mask, fl)
    rows.append({"group": "Reference (normal fundus)", "eyes": int(ref_mask.sum()), "patients": int(E_.patient[ref_mask].nunique()),
                 "rate": r_pt, "rate_lo": ci(r_bt)[0], "rate_hi": ci(r_bt)[1], "rate_seed_min": r_ps.min(), "rate_seed_max": r_ps.max()})
    for c in ["any"] + CP:
        g = drfree & (E_.any_copath.values if c == "any" else E_[c].values)
        if g.sum() == 0: continue
        g_pt, g_bt, g_ps = eye_rate(g, fl)
        rd_b = g_bt - r_bt
        s_pt, s_bt = std_ref_rate(g, ref_mask, fl)
        rows.append({"group": "Any co-pathology" if c == "any" else GNAME[c], "eyes": int(g.sum()),
                     "patients": int(E_.patient[g].nunique()), "rate": g_pt, "rate_lo": ci(g_bt)[0], "rate_hi": ci(g_bt)[1],
                     "rate_seed_min": g_ps.min(), "rate_seed_max": g_ps.max(),
                     "rd": g_pt - r_pt, "rd_lo": ci(rd_b)[0], "rd_hi": ci(rd_b)[1],
                     "rd_age_std": g_pt - s_pt, "rd_age_std_lo": ci(g_bt - s_bt)[0], "rd_age_std_hi": ci(g_bt - s_bt)[1],
                     "ratio": g_pt / r_pt})
    D = pd.DataFrame(rows); D.to_csv(RES / f"primary_{tag}.csv", index=False)
    return D


drfree = (E.dr_status == "none").values
ref = E.reference.values
PRIM = primary(E, FL, ref, drfree, "main")
H["ref_rate"] = PRIM.iloc[0][["rate", "rate_lo", "rate_hi"]].tolist()
H["primary"] = PRIM.set_index("group")[["eyes", "rate", "rd", "rd_lo", "rd_hi", "rd_age_std", "rd_age_std_lo", "rd_age_std_hi"]].round(4).to_dict("index")

# post-hoc check (not pre-registered): only patients with no DR keyword in either eye (ODIR patient label D = 0)
nodr_pt = (E.patient_D == 0).values
PH = primary(E, FL, ref & nodr_pt, drfree & nodr_pt, "posthoc_patient_dr_free")
H["posthoc_patient_dr_free"] = PH.set_index("group")[["eyes", "rate", "rd", "rd_lo", "rd_hi"]].round(4).to_dict("index")

# ------------------------------------------------------------------ accuracy on ODIR (reported once, not analysed)
known = (E.dr_status == "staged") | ((E.dr_status == "none") & (E.reference | E.any_copath))
acc = []
for i, s in enumerate(SEEDS):
    z = Z[i]; g = E.dr_stage.values[known].astype(int); f = E[f"f{s}"].values[known]
    y = g >= 2; p = f >= T[i]
    acc.append({"seed": s, "odir_eyes": int(known.sum()),
                "odir_qwk": cohen_kappa_score(g, (f[:, None] > z["cutpoints"]).sum(1), weights="quadratic"),
                "odir_auc_referable": roc_auc_score(y, f), "odir_sens": p[y].mean(), "odir_spec": 1 - p[~y].mean(),
                "ddr_test_qwk": OP.ddr_test_qwk[i], "ddr_test_auc": OP.ddr_test_auc[i],
                "ddr_test_sens": OP.ddr_test_sens[i], "ddr_test_spec": OP.ddr_test_spec[i]})
ACC = pd.DataFrame(acc); ACC.to_csv(RES / "accuracy_ddr_vs_odir.csv", index=False)
H["accuracy_mean"] = ACC.drop(columns="seed").mean().round(4).to_dict()


# ------------------------------------------------------------------ patient-level composition per 1,000 attendees
def patient_table(E_, fl, stage_col="dr_stage"):
    st = E_[stage_col].values; unst = np.isnan(st)
    Pt = pd.DataFrame({"patient": E_.patient.values, "ref_dr": np.nan_to_num(st, nan=-1) >= 2,
                       "mild": np.nan_to_num(st, nan=-1) == 1, "unst": unst, "cp": E_.any_copath.values & (E_.dr_status.values == "none"),
                       "age": E_.age.values})
    for k in range(fl.shape[1]): Pt[f"r{k}"] = fl[:, k]
    for c in CP: Pt[c] = E_[c].values & (E_.dr_status.values == "none")
    G = Pt.groupby("patient", sort=True).agg({**{c: "any" for c in ["ref_dr", "mild", "unst", "cp"] + CP},
                                             **{f"r{k}": "any" for k in range(fl.shape[1])}, "age": "first"})
    G["cat"] = np.select([G.ref_dr, G.unst, G.mild, G.cp], ["Referable DR", "DR, stage not recorded", "Mild DR only",
                                                         "No DR keyword, other disease"], "No DR keyword, no disease")
    return G


CATS = ["Referable DR", "Mild DR only", "DR, stage not recorded", "No DR keyword, other disease", "No DR keyword, no disease"]


def composition(G, tag, Wp=None):
    """Referrals per 1,000 attendees by patient category (seed mean, patient bootstrap)."""
    n = len(G); Wp = W if Wp is None else Wp
    R = np.stack([G[f"r{k}"].values for k in range(len(SEEDS))], 1).astype(np.float32)
    rows = []
    for c in CATS + ["All referred"]:
        m = np.ones(n, bool) if c == "All referred" else (G.cat == c).values
        num = np.stack([(R[:, k] * m) for k in range(R.shape[1])], 1)  # per patient
        pts = 1000 * num.sum(0) / n; boot = 1000 * np.mean([(Wp @ num[:, k]) / Wp.sum(1) for k in range(R.shape[1])], 0)
        att = 1000 * m.sum() / n
        rows.append({"category": c, "attendees_per_1000": att, "referred_per_1000": pts.mean(), "lo": ci(boot)[0],
                     "hi": ci(boot)[1], "seed_min": pts.min(), "seed_max": pts.max(),
                     "share_of_category_referred": pts.mean() / att if att else np.nan})
    D = pd.DataFrame(rows); tot = D.set_index("category").loc["All referred", "referred_per_1000"]
    D["share_of_referrals"] = D.referred_per_1000 / tot
    D.to_csv(RES / f"composition_{tag}.csv", index=False)
    return D


G = patient_table(E, FL)
COMP = composition(G, "main")
H["patients"] = len(G); H["composition"] = COMP.set_index("category").round(4).to_dict("index")
# which co-pathology groups the "useful false referrals" carry (patients may be in several groups)
uf = []
for c in CP:
    m = (G.cat == "No DR keyword, other disease") & G[c]
    ref_k = [(G[f"r{k}"] & m).sum() for k in range(3)]
    uf.append({"group": GNAME[c], "patients_with_group": int(m.sum()), "referred_mean": np.mean(ref_k),
               "referred_per_1000_attendees": 1000 * np.mean(ref_k) / len(G), "share_referred": np.mean(ref_k) / max(m.sum(), 1)})
pd.DataFrame(uf).to_csv(RES / "useful_false_referrals_by_group.csv", index=False)
# in referred "other disease" patients: was a diseased eye among the flagged eyes?
cpe = (E.any_copath & (E.dr_status == "none")).values
sh = []
for k in range(3):
    hit = pd.Series(FL[:, k] & cpe).groupby(E.patient.values).any().reindex(G.index)
    m = (G.cat == "No DR keyword, other disease") & G[f"r{k}"]
    sh.append(hit[m].mean())
H["useful_referrals_flagged_eye_diseased"] = float(np.mean(sh))

# ------------------------------------------------------------------ age gradient (DR-free eyes)
ag = []
for nm, m0 in (("Reference (normal fundus)", ref), ("Any co-pathology", drfree & E.any_copath.values)):
    for j, (_, _, lab) in enumerate(BANDS):
        m = m0 & (age_band == j); pt, bt, ps = eye_rate(m)
        ag.append({"group": nm, "age_band": lab, "eyes": int(m.sum()), "rate": pt, "lo": ci(bt)[0], "hi": ci(bt)[1]})
AG = pd.DataFrame(ag); AG.to_csv(RES / "age_gradient.csv", index=False)
# oldest minus youngest band, reference eyes
_, b_old, _ = eye_rate(ref & (age_band == 3)); _, b_yng, _ = eye_rate(ref & (age_band == 0))
p_old = AG.query("group == 'Reference (normal fundus)' and age_band == '>=70'").rate.item()
p_yng = AG.query("group == 'Reference (normal fundus)' and age_band == '<50'").rate.item()
H["age_ref_old_minus_young"] = [p_old - p_yng, *ci(b_old - b_yng)]
H["age_gradient"] = AG.round(4).to_dict("records")

# ------------------------------------------------------------------ baselines (patient level)
def policy_row(name, refer):
    n = len(G); out = {"policy": name, "referred_per_1000": 1000 * refer.mean()}
    for c in CATS: out[c] = 1000 * (refer & (G.cat == c).values).sum() / n
    out["sens_referable_patients"] = refer[(G.cat == "Referable DR").values].mean()
    out["dr_free_referred_per_1000"] = out["No DR keyword, other disease"] + out["No DR keyword, no disease"]
    return out


Rg = np.stack([G[f"r{k}"].values for k in range(3)], 1)
bl = [policy_row("Refer nobody (majority class)", np.zeros(len(G), bool))]
gr = [policy_row("DR grader", Rg[:, k]) for k in range(3)]
grm = {k: np.mean([g[k] for g in gr]) if k != "policy" else "DR grader (mean of 3 seeds)" for k in gr[0]}
bl.append(grm)
# age-only rule matched to the grader's referral volume (uses no label: only ages and the grader's referral count)
target = Rg.mean(); ages = G.age.values
cands = sorted(set(ages)); a_star = min(cands, key=lambda a: abs((ages >= a).mean() - target))
bl.append(policy_row(f"Age-only rule (age >= {a_star}, volume-matched)", ages >= a_star))
oracle = (G.cat != "No DR keyword, no disease").values
bl.append(policy_row("Oracle: any non-normal keyword", oracle))
BL = pd.DataFrame(bl); BL.to_csv(RES / "baselines.csv", index=False)
H["baselines"] = BL.round(3).to_dict("records")

# ------------------------------------------------------------------ sensitivity 1: eyes with a quality keyword removed
keep = ~E.quality_kw.values
E1 = E[keep].reset_index(drop=True); FL1 = FL[keep]
pid_full, W_full, P_full = pid, W, P
pid = pd.factorize(E1.patient)[0]; P = pid.max() + 1
W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(B)]).astype(np.float32)
age_band_full = age_band; age_band = np.select([(E1.age >= lo) & (E1.age < hi) for lo, hi, _ in BANDS], range(len(BANDS)))
S1 = primary(E1, FL1, E1.reference.values, (E1.dr_status == "none").values, "sens_no_quality")
G1 = patient_table(E1, FL1); C1 = composition(G1, "sens_no_quality")
H["sens_no_quality"] = {"eyes_removed": int((~keep).sum()), "primary": S1.set_index("group")[["eyes", "rate", "rd", "rd_lo", "rd_hi"]].round(4).to_dict("index"),
                        "composition": C1.set_index("category")[["referred_per_1000", "share_of_referrals"]].round(4).to_dict("index")}
pid, W, P, age_band = pid_full, W_full, P_full, age_band_full

# ------------------------------------------------------------------ sensitivity 2: alternative parse (unstaged DR = referable)
G2 = patient_table(E, FL, "dr_stage_alt"); C2 = composition(G2, "sens_altparse")
alt_known = known | (E.dr_status == "unstaged")
sens_alt = [((E[f"f{s}"].values >= T[i])[alt_known & (E.dr_stage_alt >= 2)]).mean() for i, s in enumerate(SEEDS)]
H["sens_altparse"] = {"composition": C2.set_index("category")[["referred_per_1000", "share_of_referrals"]].round(4).to_dict("index"),
                      "eye_sensitivity_alt": float(np.mean(sens_alt)), "unstaged_eyes": int((E.dr_status == "unstaged").sum())}

# ------------------------------------------------------------------ sensitivity 3: JSIEC-1000 (second clinic; image = unit)
if (RES / "jsiec_scores.csv").exists():
    J = pd.read_csv(RES / "jsiec_scores.csv")
    JF = np.stack([J[f"f_s{s}"].values >= T[i] for i, s in enumerate(SEEDS)], 1)
    DRCLS = {"0.3.DR1": "DR, non-referable", "1.0.DR2": "DR, referable", "1.1.DR3": "DR, referable",
             "29.1.Blur fundus with suspected PDR": "DR, referable"}
    LESION = {"20.Massive hard exudates", "22.Cotton-wool spots", "25.Preretinal hemorrhage", "26.Fibrosis", "27.Laser Spots",
              "6.Maculopathy"}
    QUAL = {"29.0.Blur fundus without PDR"}
    J["role"] = [DRCLS.get(c, "DR-like lesion, cause not given" if c in LESION else ("Image quality" if c in QUAL else
                 ("Reference (normal)" if c == "0.0.Normal" else "Co-pathology"))) for c in J.cls]
    nJ = len(J); WJ = np.stack([np.bincount(rng.integers(0, nJ, nJ), minlength=nJ) for _ in range(B)]).astype(np.float32)


    def jrate(m):
        pts = JF[m].mean(0); boot = np.mean([(WJ[:, m] @ JF[m, k]) / WJ[:, m].sum(1) for k in range(3)], 0)
        return pts.mean(), boot, pts


    jr = []
    r_pt, r_bt, _ = jrate((J.role == "Reference (normal)").values)
    for c, sub in J.groupby("cls"):
        m = (J.cls == c).values; pt, bt, ps = jrate(m)
        jr.append({"class": c, "role": sub.role.iloc[0], "images": int(m.sum()), "rate": pt, "lo": ci(bt)[0], "hi": ci(bt)[1],
                   "rd_vs_normal": pt - r_pt if sub.role.iloc[0] == "Co-pathology" else np.nan,
                   "rd_lo": ci(bt - r_bt)[0] if sub.role.iloc[0] == "Co-pathology" else np.nan,
                   "rd_hi": ci(bt - r_bt)[1] if sub.role.iloc[0] == "Co-pathology" else np.nan})
    for role in ["Reference (normal)", "Co-pathology", "DR, referable", "DR, non-referable", "DR-like lesion, cause not given", "Image quality"]:
        m = (J.role == role).values; pt, bt, _ = jrate(m)
        jr.append({"class": f"[pooled] {role}", "role": role, "images": int(m.sum()), "rate": pt, "lo": ci(bt)[0], "hi": ci(bt)[1],
                   "rd_vs_normal": pt - r_pt if role == "Co-pathology" else np.nan,
                   "rd_lo": ci(bt - r_bt)[0] if role == "Co-pathology" else np.nan, "rd_hi": ci(bt - r_bt)[1] if role == "Co-pathology" else np.nan})
    JR = pd.DataFrame(jr); JR.to_csv(RES / "jsiec_rates.csv", index=False)
    H["jsiec"] = JR[JR["class"].str.startswith("[pooled]")].set_index("class").round(4).to_dict("index")
    # Share of the grader's DR-free JSIEC referrals that carry another disease
    fl_free = JF[(J.role.isin(["Reference (normal)", "Co-pathology"])).values]
    H["jsiec_share_dr_free_referrals_with_copath"] = float(np.mean([JF[(J.role == "Co-pathology").values, k].sum() / fl_free[:, k].sum() for k in range(3)]))

(RES / "headline.json").write_text(json.dumps(H, indent=1, default=float))
pd.set_option("display.width", 250)
print(OP.round(3).to_string()); print(ACC.round(3).to_string())
print(PRIM.round(3).to_string()); print(COMP.round(3).to_string()); print(BL.round(1).to_string())
print(AG.round(3).to_string()); print(S1.round(3)[["group", "eyes", "rate", "rd", "rd_lo", "rd_hi"]].to_string())
print(C2.round(3).to_string())
if "jsiec" in H: print(JR.round(3).to_string())
print({k: H[k] for k in ["age_ref_old_minus_young", "sens_altparse", "jsiec_share_dr_free_referrals_with_copath"] if k in H})
