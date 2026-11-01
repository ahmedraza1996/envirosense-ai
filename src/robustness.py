"""How much does the Siamese U-Net lose when the before image is not registered to the after image?

Hold split (every 6th pair, 156 tiles): the pre image is shifted or rotated before inference and the xView2 score is
re-computed against the unchanged labels. Last rows: translation corrected by phase correlation (src/align.py).

  uv run --no-sync python src/robustness.py --run S_r34_paired_ext
"""
import argparse
import json

import cv2
import numpy as np
import torch

import seg_benchmark
from align import align_pre
from seg_benchmark import MEAN, ROOT, STD, XBD, Pairs, SiameseUNet, evaluate, list_pairs


def warp(img, dx=0.0, dy=0.0, deg=0.0, scale=1.0):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, scale)
    m[:, 2] += (dx, dy)
    return cv2.warpAffine(np.ascontiguousarray(img), m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class Perturbed(Pairs):
    cond = {}

    def __getitem__(self, i):
        split, pid = self.items[i]
        load = lambda name, flag=cv2.IMREAD_COLOR: cv2.imread(str(XBD / split / name), flag)
        pre = load(f"images/{pid}_pre_disaster.png")[:, :, ::-1]
        post = load(f"images/{pid}_post_disaster.png")[:, :, ::-1]
        loc = load(f"targets/{pid}_pre_disaster_target.png", cv2.IMREAD_UNCHANGED)
        dmg = load(f"targets/{pid}_post_disaster_target.png", cv2.IMREAD_UNCHANGED)
        c = self.cond
        pre = warp(pre, c.get("dx", 0), c.get("dy", 0), c.get("deg", 0), c.get("scale", 1))
        if c.get("align"):
            pre, _ = align_pre(pre, post)
        norm = lambda a: torch.from_numpy(((np.asarray(a, np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())
        return norm(pre), norm(post), torch.from_numpy((loc > 0).astype(np.float32)), torch.from_numpy(dmg.astype(np.int64)), pid


CONDITIONS = [
    ("as stored (xBD pairs)", {}),
    ("shift 4 px (2 m)", {"dx": 4}), ("shift 8 px (4 m)", {"dx": 8}), ("shift 16 px (8 m)", {"dx": 16}),
    ("shift 32 px (16 m)", {"dx": 32}),
    ("rotate 1 deg", {"deg": 1}), ("rotate 2 deg", {"deg": 2}), ("rotate 5 deg", {"deg": 5}),
    ("scale 3% (altitude / zoom)", {"scale": 1.03}),
    ("shift 16 px, auto-aligned", {"dx": 16, "align": True}), ("shift 32 px, auto-aligned", {"dx": 32, "align": True}),
    ("rotate 2 deg, translation-only align", {"deg": 2, "align": True}),
    ("rotate 5 deg, translation-only align", {"deg": 5, "align": True}),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="S_r34_paired_ext")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--gpu-mem-frac", type=float, default=0.6)
    a = p.parse_args()
    dev = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac, dev)
    ck = torch.load(ROOT / "runs" / a.run / "best.pt", map_location="cpu", weights_only=False)
    net = SiameseUNet(ck["args"]["encoder"], mode=ck["args"]["mode"])
    net.load_state_dict(ck["model"])
    net = net.to(dev).eval()
    items = list_pairs("hold")[::6]
    out = []
    seg_benchmark.Pairs = Perturbed
    with torch.no_grad():
        for name, cond in CONDITIONS:
            Perturbed.cond = cond
            r = evaluate(net, items, dev, 2)
            out.append({"condition": name, **{k: float(v) for k, v in r.items()}})
            print(f"{name:42s} score {r['score']:.3f}  loc {r['loc_f1']:.3f}  dmg {r['dmg_f1']:.3f}", flush=True)
    (ROOT / "runs" / a.run / "robustness.json").write_text(json.dumps({"n_pairs": len(items), "results": out}, indent=2))


if __name__ == "__main__":
    main()
