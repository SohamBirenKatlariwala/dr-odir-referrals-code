# Audit of the ODIR-5K keyword parse (2026-11-29)

Source: official `data.xlsx` of ODIR-5K (Kaggle mirror andrewmvd/ocular-disease-recognition-odir5k), 3,500 patients,
7,000 eyes, one free-text keyword list per eye. Mapping: `keyword_map.csv` (every distinct keyword, its eye count and label).

## 1. Manual audit of 100 eyes (`audit_sample.csv`)
Stratified random sample (numpy/pandas random_state 8): 25 reference eyes ("normal fundus"), 30 eyes with a staged DR
keyword, 10 with an unstaged DR keyword, 30 DR-free eyes with a co-pathology keyword, 5 eyes with only a quality keyword.
Each eye's raw keyword string was read and compared with the parsed DR stage, DR status, quality flag and co-pathology
groups. Result: 100/100 parsed labels agree with the keyword text (no parsing error). Items flagged for the paper:
- "maculopathy" (28 eyes) names no cause; it is mapped to *Other fundus finding* but may be diabetic maculopathy.
- laser keywords without a DR keyword (25 DR-free eyes) are probably treated retinopathy; DR-free by keyword only.
- the audit checks the parse against the keywords, not the keywords against the images (no re-grading was done).

## 2. Automatic check against ODIR's patient-level labels (all 3,500 patients)
- ODIR label D (diabetic retinopathy) vs any DR keyword in either eye: 3,498/3,500 agree. Two patients (1020, 1277)
  have "intraretinal hemorrhage" (parsed as DR, stage not recorded) but D = 0.
- ODIR label N (normal) vs both eyes parsed as reference: 3,496/3,500 agree. Four N = 1 patients (3265, 3402, 4149, 4290)
  have one eye with only a quality keyword ("lens dust", "low image quality"), which the parse does not call normal.
