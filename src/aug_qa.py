"""Look at the augmentation: real training tiles, each shown as pre | post with the building outline and damage classes drawn from the AUGMENTED masks.
If the masks follow the images, the outlines sit on the buildings in every panel. Writes reports/aug_examples.jpg.

  uv run --no-sync python src/aug_qa.py [--n 6] [--seed 1]
"""
import argparse

import cv2
import numpy as np

import augment
from seg_benchmark import ROOT, XBD, list_pairs

COLOURS = {1: (63, 143, 95), 2: (217, 165, 32), 3: (217, 98, 43), 4: (179, 38, 30)}      # no damage, minor, major, destroyed (RGB)


def draw(img, loc, dmg):
    out = np.clip(img, 0, 255).astype(np.uint8).copy()
    for k, rgb in COLOURS.items():
        m = (dmg == k).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, rgb, 2)
    cs, _ = cv2.findContours((loc > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, (255, 255, 255), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--crop", type=int, default=384)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cfg = augment.AugConfig.preset("robust")
    pairs = [x for x in list_pairs("hold") if "santa-rosa" in x[1] or "harvey" in x[1] or "michael" in x[1] or "palu" in x[1]]
    rows = []
    for split, pid in [pairs[i] for i in rng.choice(len(pairs), a.n, replace=False)]:
        load = lambda name, flag=cv2.IMREAD_COLOR: cv2.imread(str(XBD / split / name), flag)
        pre, post = load(f"images/{pid}_pre_disaster.png")[:, :, ::-1], load(f"images/{pid}_post_disaster.png")[:, :, ::-1]
        loc, dmg = load(f"targets/{pid}_pre_disaster_target.png", cv2.IMREAD_UNCHANGED), load(f"targets/{pid}_post_disaster_target.png", cv2.IMREAD_UNCHANGED)
        p = augment.sample(cfg, rng, a.crop)
        o = augment.apply(pre, post, loc, dmg, p, a.crop, rng)
        plain = [x[:a.crop, :a.crop] for x in (pre, post, loc, dmg)]
        panels = [draw(plain[0], plain[2], plain[3]), draw(plain[1], plain[2], plain[3]), draw(o[0], o[2], o[3]), draw(o[1], o[2], o[3])]
        row = np.concatenate(panels, 1)
        cap = f"rot {p['angle']:+.0f} deg, zoom {p['zoom']:.2f}, flip {int(p['flip'])}, pre persp {'yes' if p['persp'] else 'no'}"
        for col, th in (((255, 255, 255), 3), ((0, 0, 0), 1)):
            cv2.putText(row, cap, (2 * a.crop + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th, cv2.LINE_AA)
            cv2.putText(row, pid, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, th, cv2.LINE_AA)
        rows.append(row)
    img = np.concatenate(rows, 0)
    for k, t in enumerate(("original pre", "original post", "augmented pre", "augmented post")):
        cv2.putText(img, t, (k * a.crop + 6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2, cv2.LINE_AA)
    out = ROOT / "reports" / "aug_examples.jpg"
    cv2.imwrite(str(out), img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", out, img.shape)


if __name__ == "__main__":
    main()
