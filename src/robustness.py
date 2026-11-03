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

import augment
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
        if c.get("scene_deg"):                                   # the whole scene turned: images and labels together (labels by nearest neighbour)
            m = cv2.getRotationMatrix2D((511.5, 511.5), c["scene_deg"], 1.0)
            w = lambda a, f: cv2.warpAffine(np.ascontiguousarray(a), m, (1024, 1024), flags=f, borderMode=cv2.BORDER_CONSTANT)
            pre, post, loc, dmg = w(pre, cv2.INTER_LINEAR), w(post, cv2.INTER_LINEAR), w(loc, cv2.INTER_NEAREST), w(dmg, cv2.INTER_NEAREST)
        pre = warp(pre, c.get("dx", 0), c.get("dy", 0), c.get("deg", 0), c.get("scale", 1))
        if c.get("persp"):                                       # pre only: a different viewing angle
            src = np.float32([[0, 0], [1024, 0], [1024, 1024], [0, 1024]])
            pre = cv2.warpPerspective(np.ascontiguousarray(pre), cv2.getPerspectiveTransform(src, src + np.float32(c["persp"])), (1024, 1024),
                                      flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        rng = np.random.default_rng(0)
        for img_key in ("photo_pre", "photo_post"):
            if c.get(img_key):
                q = {**NEUTRAL, **c[img_key]}
                if img_key == "photo_pre":
                    pre = augment.photo(pre, q, rng)
                else:
                    post = augment.photo(post, q, rng)
        if c.get("align"):
            pre, _ = align_pre(pre, post)
        norm = lambda a: torch.from_numpy(((np.asarray(a, np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())
        return norm(pre), norm(post), torch.from_numpy((loc > 0).astype(np.float32)), torch.from_numpy(dmg.astype(np.int64)), pid


NEUTRAL = dict(gain=[1, 1, 1], alpha=1.0, beta=0.0, gamma=1.0, sat=1.0, hue=0.0, noise=0.0, blur=0.0, haze=0.0)
CORNERS = [[26, 18], [-22, 26], [18, -26], [-18, -14]]           # about 2.5% of the tile: the corners move by 14 to 32 px

# the first thirteen are the registration conditions of earlier experiments; the rest (colour, viewing angle, orientation) are new from E18 on
CONDITIONS = [
    ("as stored (xBD pairs)", {}),
    ("shift 4 px (2 m)", {"dx": 4}), ("shift 8 px (4 m)", {"dx": 8}), ("shift 16 px (8 m)", {"dx": 16}),
    ("shift 32 px (16 m)", {"dx": 32}),
    ("rotate 1 deg", {"deg": 1}), ("rotate 2 deg", {"deg": 2}), ("rotate 5 deg", {"deg": 5}),
    ("scale 3% (altitude / zoom)", {"scale": 1.03}),
    ("shift 16 px, auto-aligned", {"dx": 16, "align": True}), ("shift 32 px, auto-aligned", {"dx": 32, "align": True}),
    ("rotate 2 deg, translation-only align", {"deg": 2, "align": True}),
    ("rotate 5 deg, translation-only align", {"deg": 5, "align": True}),
    ("before image 30% darker", {"photo_pre": {"alpha": 0.7}}), ("after image 30% brighter", {"photo_post": {"alpha": 1.3}}),
    ("colour cast on after (warm)", {"photo_post": {"gain": [1.12, 1.0, 0.88]}}), ("haze on after (20%)", {"photo_post": {"haze": 0.2}}),
    ("gamma 0.7 on before", {"photo_pre": {"gamma": 0.7}}), ("before and after in different colour", {"photo_pre": {"gain": [0.9, 1.0, 1.1], "sat": 0.7}, "photo_post": {"gain": [1.1, 1.0, 0.9], "sat": 1.3}}),
    ("viewing angle: before warped (perspective 2.5%)", {"persp": CORNERS}),
    ("whole scene rotated 30 deg", {"scene_deg": 30}), ("whole scene rotated 90 deg", {"scene_deg": 90}),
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
