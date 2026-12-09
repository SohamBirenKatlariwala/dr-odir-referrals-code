"""Per-eye label parse of ODIR-5K diagnostic keywords (official data.xlsx, 3,500 patients, 7,000 eyes).

Writes results/keyword_map.csv (every keyword string, its count and the label it maps to) and
results/odir_eyes.csv (one row per eye). The mapping is fixed here, before any model score is looked at.
Usage: python p8_parse.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
XLSX = (DATA / "ODIR5K_kaggle/extracted/ODIR-5K/ODIR-5K/data.xlsx")

DR_STAGE = {"mild nonproliferative retinopathy": 1, "moderate non proliferative retinopathy": 2,
            "severe nonproliferative retinopathy": 3, "proliferative diabetic retinopathy": 4,
            "severe proliferative diabetic retinopathy": 4}
DR_UNSTAGED = {"diabetic retinopathy", "suspected diabetic retinopathy", "suspicious diabetic retinopathy",
               "suspected moderate non proliferative retinopathy", "intraretinal hemorrhage",
               "intraretinal microvascular abnormality", "suspected microvascular anomalies"}
QUALITY = {"lens dust", "low image quality", "image offset", "no fundus image", "anterior segment image",
           "optic disk photographically invisible"}
GROUPS = {  # co-pathology group -> keyword strings (exact match after lower-casing and trimming)
    "AMD": ["dry age-related macular degeneration", "wet age-related macular degeneration",
            "age-related macular degeneration"],
    "Drusen": ["drusen"],
    "Hypertensive retinopathy": ["hypertensive retinopathy", "arteriosclerosis"],
    "Retinal vascular occlusion": ["branch retinal vein occlusion", "central retinal vein occlusion",
                                   "old branch retinal vein occlusion", "old central retinal vein occlusion",
                                   "central retinal artery occlusion", "branch retinal artery occlusion"],
    "Myopic fundus": ["pathological myopia", "myopia retinopathy", "myopic retinopathy", "myopic maculopathy"],
    "Glaucoma (incl. suspected)": ["glaucoma", "suspected glaucoma"],
    "Epiretinal membrane": ["macular epiretinal membrane", "epiretinal membrane", "epiretinal membrane over the macula",
                            "suspected macular epimacular membrane", "optic disk epiretinal membrane"],
    "Laser scars": ["laser spot", "post retinal laser surgery", "post laser photocoagulation",
                    "fundus laser photocoagulation spots"],
    "Cataract / media opacity": ["cataract", "suspected cataract", "refractive media opacity", "vitreous opacity",
                                 "asteroid hyalosis", "silicone oil eye"],
    "Vitreous degeneration": ["vitreous degeneration"],
    "Myelinated nerve fibres": ["myelinated nerve fibers"],
}
KW2G = {k: g for g, ks in GROUPS.items() for k in ks}
OTHER = "Other fundus finding"
GCOL = {g: "cp_" + re.sub(r"[^a-z]+", "_", g.lower()).strip("_") for g in list(GROUPS) + [OTHER]}


def tokens(s):
    return [t.strip().replace("  ", " ") for t in re.split("[\uff0c,]", str(s).lower()) if t.strip()]


def role(t):
    if t == "normal fundus": return "normal", ""
    if t in DR_STAGE: return "DR stage", f"DR{DR_STAGE[t]}"
    if t in DR_UNSTAGED: return "DR unstaged", "DR, stage unknown"
    if t in QUALITY: return "image quality", "quality keyword"
    return "co-pathology", KW2G.get(t, OTHER)


def main():
    x = pd.read_excel(XLSX)
    rows = []
    for _, r in x.iterrows():
        for side, kc, fc in (("L", "Left-Diagnostic Keywords", "Left-Fundus"), ("R", "Right-Diagnostic Keywords", "Right-Fundus")):
            tk = tokens(r[kc]); roles = [role(t) for t in tk]
            stages = [DR_STAGE[t] for t in tk if t in DR_STAGE]
            unst = any(t in DR_UNSTAGED for t in tk)
            d = {"patient": int(r.ID), "eye": side, "image": r[fc], "age": int(r["Patient Age"]), "sex": r["Patient Sex"],
                 "keywords": "; ".join(tk), "n_kw": len(tk),
                 "dr_stage": max(stages) if stages else (np.nan if unst else 0),
                 "dr_status": "staged" if stages else ("unstaged" if unst else "none"),
                 "quality_kw": any(t in QUALITY for t in tk),
                 "normal_kw": "normal fundus" in tk,
                 "patient_D": int(r.D), "patient_N": int(r.N)}
            for g in GCOL:
                d[GCOL[g]] = any(ro == "co-pathology" and lab == g for ro, lab in roles)
            d["any_copath"] = any(d[c] for c in GCOL.values())
            # reference eye: no DR keyword, no co-pathology keyword, labelled "normal fundus" (quality keywords allowed)
            d["reference"] = d["dr_status"] == "none" and not d["any_copath"] and d["normal_kw"]
            # alternative parse: an unstaged DR keyword counts as referable (stage 2)
            d["dr_stage_alt"] = 2 if (unst and not stages) else d["dr_stage"]
            rows.append(d)
    E = pd.DataFrame(rows)
    E.to_csv(OUT / "odir_eyes.csv", index=False)
    # keyword map
    cnt = {}
    for kw in E.keywords:
        for t in kw.split("; "):
            if t: cnt[t] = cnt.get(t, 0) + 1
    M = pd.DataFrame([(t, n, *role(t)) for t, n in cnt.items()], columns=["keyword", "eyes", "role", "label"])
    M = M.sort_values(["role", "label", "eyes"], ascending=[True, True, False])
    M.to_csv(OUT / "keyword_map.csv", index=False)
    print(len(x), "patients", len(E), "eyes")
    print(E.dr_status.value_counts(), E.dr_stage.value_counts(dropna=False).sort_index())
    print("reference eyes", E.reference.sum(), "| DR-free eyes with co-pathology", (E.any_copath & (E.dr_status == "none")).sum())
    for g, c in GCOL.items():
        print(f"{g:32s} all {E[c].sum():4d}  DR-free {(E[c] & (E.dr_status == 'none')).sum():4d}")
    print("eyes with no keyword:", (E.n_kw == 0).sum(), "| quality-keyword eyes:", E.quality_kw.sum(),
          "| quality-only eyes:", (E.quality_kw & ~E.normal_kw & ~E.any_copath & (E.dr_status == 'none')).sum())
    # automatic consistency check against the patient-level one-hot labels (D = diabetic retinopathy, N = normal)
    P = E.groupby("patient").agg(kwDR=("dr_status", lambda s: (s != "none").any()), D=("patient_D", "first"),
                                 N=("patient_N", "first"), allnorm=("reference", "all"))
    print("patient D vs any DR keyword:\n", pd.crosstab(P.D, P.kwDR))
    print("patient N vs both eyes reference:\n", pd.crosstab(P.N, P.allnorm))
    P.to_csv(OUT / "patient_label_crosscheck.csv")


if __name__ == "__main__":
    main()
