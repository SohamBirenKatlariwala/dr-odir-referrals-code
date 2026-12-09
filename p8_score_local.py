"""Score images locally on CPU with the saved DDR graders (p8_s<seed>.pt), same preprocessing as the
Kaggle notebook (retina box from max RGB > 15, square zero pad, JPEG draft decode, 384 px bilinear, ImageNet mean/SD).

  python p8_score_local.py check   # re-score 40 ODIR images and compare with the Kaggle scores (reproducibility)
  python p8_score_local.py jsiec   # score all JSIEC-1000 images -> results/jsiec_scores.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
RES = 384
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ODIR = (DATA / "ODIR5K_kaggle/extracted/ODIR-5K/ODIR-5K/Training Images")
JSIEC = (DATA / "JSIEC1000/extracted/1000images")
Image.MAX_IMAGE_PIXELS = None


def load(path, R=RES):
    im = Image.open(path); im.draft("RGB", (2 * R, 2 * R)); a = np.asarray(im.convert("RGB"))
    m = a.max(2) > 15
    if m.any():
        r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]; a = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    h, w = a.shape[:2]; s = max(h, w); sq = np.zeros((s, s, 3), np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    return np.asarray(Image.fromarray(sq).resize((R, R), Image.BILINEAR))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        bb = torchvision.models.efficientnet_b0(weights=None); bb.classifier = nn.Identity(); self.bb = bb
        self.score = nn.Linear(1280, 1, bias=False)
        self.t1 = nn.Parameter(torch.zeros(1)); self.dl = nn.Parameter(torch.zeros(3))

    def cut(self): return torch.cat([self.t1, self.t1 + torch.cumsum(F.softplus(self.dl), 0)])

    def forward(self, x): return self.score(self.bb(x)).squeeze(1)


def models():
    out = []
    for s in (0, 1, 2):
        m = Net(); m.load_state_dict(torch.load(HERE / f"p8_s{s}_download/p8/p8_s{s}.pt", map_location="cpu")); m.eval()
        out.append(m)
    return out


@torch.no_grad()
def score(ms, paths, bs=16):
    F_ = np.zeros((len(paths), len(ms)), np.float32)
    for i in range(0, len(paths), bs):
        x = torch.from_numpy(np.stack([load(p) for p in paths[i:i + bs]])).permute(0, 3, 1, 2).float().div(255)
        x = (x - MEAN) / STD
        for k, m in enumerate(ms): F_[i:i + bs, k] = m(x).numpy()
        if i % 160 == 0: print(i, flush=True)
    return F_


def main():
    torch.set_num_threads(8); ms = models()
    if sys.argv[1] == "check":
        z = [np.load(HERE / f"p8_s{s}_download/p8/p8_s{s}.npz", allow_pickle=True) for s in (0, 1, 2)]
        idx = np.where(z[0]["dataset"] == "odir")[0][::175][:40]
        names = z[0]["image"][idx]; F_ = score(ms, [str(ODIR / n) for n in names])
        ref = np.stack([zz["f"][idx] for zz in z], 1)
        d = np.abs(F_ - ref); print("max |local - kaggle| =", d.max(), "mean =", d.mean())
        for k, m in enumerate(ms): print("cutpoints seed", k, m.cut().detach().numpy(), z[k]["cutpoints"])
        pd.DataFrame({"image": names, **{f"local_s{k}": F_[:, k] for k in range(3)},
                      **{f"kaggle_s{k}": ref[:, k] for k in range(3)}}).to_csv(OUT / "local_vs_kaggle_check.csv", index=False)
    else:
        paths = sorted(p for p in JSIEC.rglob("*") if p.is_file())
        F_ = score(ms, [str(p) for p in paths])
        pd.DataFrame({"image": [p.name for p in paths], "cls": [p.parent.name for p in paths],
                      **{f"f_s{k}": F_[:, k] for k in range(3)}}).to_csv(OUT / "jsiec_scores.csv", index=False)
        print("wrote", len(paths))


if __name__ == "__main__":
    main()
