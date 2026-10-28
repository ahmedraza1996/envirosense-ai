"""Render validation examples from a seg_benchmark checkpoint: after image | true damage map | predicted damage map.

Colours on buildings: green = no damage, yellow = minor, orange = major, red = destroyed (non-building pixels dimmed).
Uses the same validation pairs as training (same seed). Picks the most-damaged pairs plus a few random ones.

  uv run python src/visualize_seg.py --run S_r34_post --gpu 1
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from seg_benchmark import XBD, Pairs, SiameseUNet, list_pairs  # noqa: E402

COLOURS = {1: (60, 200, 60), 2: (240, 230, 40), 3: (255, 140, 0), 4: (230, 30, 30)}  # RGB


def paint(img, dmg):
    out = (img.astype(np.float32) * 0.45).astype(np.uint8)
    for c, rgb in COLOURS.items():
        m = dmg == c
        out[m] = (0.35 * img[m] + 0.65 * np.array(rgb)).astype(np.uint8)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--n-damaged", type=int, default=4)
    p.add_argument("--n-random", type=int, default=2)
    a = p.parse_args()
    ckpt = torch.load(ROOT / "runs" / a.run / "best.pt", map_location="cpu")
    args = ckpt["args"]
    device = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_per_process_memory_fraction(0.3, device)
    model = SiameseUNet(args["encoder"], mode=args["mode"]).to(device).eval()
    model.load_state_dict(ckpt["model"])

    pool = list_pairs("train") + list_pairs("tier3")
    rng = np.random.default_rng(args["seed"])
    val_idx = sorted(rng.choice(len(pool), int(0.1 * len(pool)), replace=False).tolist())
    val = [pool[i] for i in val_idx]
    damaged = []
    for split, pid in val:
        t = cv2.imread(str(XBD / split / "targets" / f"{pid}_post_disaster_target.png"), cv2.IMREAD_UNCHANGED)
        damaged.append(((t >= 2).sum(), (split, pid)))
    damaged.sort(reverse=True)
    picks = [x for _, x in damaged[: a.n_damaged]]
    picks += [val[i] for i in np.random.default_rng(1).choice(len(val), a.n_random, replace=False)]

    rows = []
    ds = Pairs(picks, train=False)
    with torch.no_grad():
        for i in range(len(ds)):
            pre, post, _, dmg_t, pid = ds[i]
            loc_logit, dmg_logit = model(pre[None].to(device), post[None].to(device))
            lp = (torch.sigmoid(loc_logit[0]) > 0.5).cpu().numpy()
            dp = ((dmg_logit[0].argmax(0) + 1).cpu().numpy() * lp).astype(np.uint8)
            img = cv2.imread(str(XBD / picks[i][0] / "images" / f"{pid}_post_disaster.png"))[:, :, ::-1]
            panel = np.concatenate([img, np.full((1024, 12, 3), 255, np.uint8), paint(img, dmg_t.numpy()),
                                    np.full((1024, 12, 3), 255, np.uint8), paint(img, dp)], 1)
            panel = cv2.resize(panel, (panel.shape[1] // 2, panel.shape[0] // 2), interpolation=cv2.INTER_AREA)
            cv2.putText(panel, pid, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            rows.append(panel)
    out = ROOT / "reports" / f"{a.run}_epoch{ckpt['epoch']}_examples.jpg"
    sheet = np.concatenate([np.concatenate([r, np.full((10, r.shape[1], 3), 255, np.uint8)]) for r in rows])
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", out)


if __name__ == "__main__":
    main()
