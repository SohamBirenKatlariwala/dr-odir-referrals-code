# When a Diabetic Retinopathy Grader Meets a General Eye Clinic: False Referrals From Coexisting Retinal Disease

Code and result tables for the paper of the same title. A ResNet-50 DR grader is trained on DDR (three seeds) and
applied to ODIR-5K, a general eye-clinic dataset whose diagnostic keywords name coexisting diseases. The analysis
asks how many referrals of eyes without DR are caused by other retinal disease, and how this changes with
age, image quality and the operating point.

## Contents
| Path | What it is |
|---|---|
| `notebooks/train.ipynb` | Training and scoring notebook (Kaggle, GPU). Set `SEED` to 0, 1 or 2 in its first code cell; these are the three runs. It writes the model and the DDR and ODIR scores. |
| `p8_s{0,1,2}_download/p8/` | Output of the three runs: `p8_s<seed>.npz` (scores for every DDR and ODIR image), `summary_*.json`, `log_*.json`. Model weights are not included. |
| `p8_parse.py` | Parses the ODIR-5K diagnostic keywords into disease groups. Writes `results/odir_eyes.csv`, `results/keyword_map.csv`, the patient-label cross-check and the 100-eye parse audit (`results/audit_*`). Needs `data.xlsx` from ODIR-5K. |
| `p8_score_local.py` | `check`: re-scores images on the CPU to confirm the Kaggle scores; `jsiec`: scores the JSIEC-1000 images (`results/jsiec_scores.csv`). Needs the model weights and the images. |
| `p8_analysis.py` | Every table and number in the paper. Writes `results/*.csv` and `results/headline.json`. |
| `p8_review_extras.py`, `p8_review_extras2.py` | Additional checks (resolution strata, strict-threshold policy, per-group useful referrals). The first needs the ODIR images to read their resolution. |
| `p8_local_recal.py` | Local recalibration of the referral threshold on ODIR (`results/local_recal.*`). |
| `make_figures_p8.py` | Draws the forest, composition and age figures into `figures/`. |
| `results/` | All result tables, including the inputs computed outside this folder (`odir_eyes.csv`, `jsiec_scores.csv`, `nan_rescore.csv`). |

## Data (not included)
Download from Kaggle:
- DDR: `anshulkhanna/ddrdataset`
- ODIR-5K: `andrewmvd/ocular-disease-recognition-odir5k`
- JSIEC-1000 (only for `p8_score_local.py jsiec`)

The notebook finds its inputs under `/kaggle/input/` by file name. The local scripts read the datasets from the
folder given by the environment variable `DR_DATA` (default `./data`), with this layout:
```
<DR_DATA>/ODIR5K_kaggle/extracted/ODIR-5K/ODIR-5K/data.xlsx
<DR_DATA>/ODIR5K_kaggle/extracted/ODIR-5K/ODIR-5K/Training Images/
<DR_DATA>/JSIEC1000/extracted/1000images/
```

## Reproduce
1. Optional: run `notebooks/train.ipynb` on Kaggle with a GPU for seeds 0, 1 and 2, and put each output folder in
   `p8_s<seed>_download/p8/`. The outputs of our runs are already included.
2. `pip install -r requirements.txt`
3. Recompute the tables and figures from the saved scores:
   ```
   python p8_analysis.py
   python p8_review_extras2.py
   python p8_local_recal.py
   python make_figures_p8.py
   ```
   With the ODIR-5K files in `DR_DATA`, also `python p8_parse.py` and `python p8_review_extras.py`.

## Notes
- One ODIR score (image `2102_left`, seed 0) was NaN on Kaggle because of a float16 overflow. It is replaced by the
  float32 score computed locally (`results/nan_rescore.csv`); `p8_analysis.py` applies the replacement.
- All bootstrap intervals use fixed seeds, so the scripts regenerate the tables exactly.
