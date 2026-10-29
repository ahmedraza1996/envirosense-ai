"""Does pre/post misregistration explain why early fusion (E12) scored below post-only (E09)?

Re-scores a trained U-Net on test and hold with each pre image co-registered to its post image (src/align.py) and
compares with the unaligned score. Also writes the per-pair shifts measured over the split.

  uv run --no-sync python src/eval_aligned.py --run S_r34_early
"""
import argparse
import json

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from align import align_post, align_pre
import seg_benchmark
from seg_benchmark import MEAN, ROOT, STD, XBD, Pairs, SiameseUNet, evaluate, list_pairs


class AlignedPairs(Pairs):
    move = "pre"   # which image is moved onto the other

    def __getitem__(self, i):
        split, pid = self.items[i]
        load = lambda name, flag=cv2.IMREAD_COLOR: cv2.imread(str(XBD / split / name), flag)
        pre = load(f"images/{pid}_pre_disaster.png")[:, :, ::-1]
        post = load(f"images/{pid}_post_disaster.png")[:, :, ::-1]
        loc = load(f"targets/{pid}_pre_disaster_target.png", cv2.IMREAD_UNCHANGED)
        dmg = load(f"targets/{pid}_post_disaster_target.png", cv2.IMREAD_UNCHANGED)
        if self.move == "pre":
            pre, _ = align_pre(pre, post)
        else:
            post, _ = align_post(pre, post)
        norm = lambda a: torch.from_numpy(((np.asarray(a, np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())
        return norm(pre), norm(post), torch.from_numpy((loc > 0).astype(np.float32)), \
            torch.from_numpy(dmg.astype(np.int64)), pid


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="S_r34_early")
    p.add_argument("--move", choices=["pre", "post"], default="pre", help="image moved onto the other")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--gpu-mem-frac", type=float, default=0.6)
    a = p.parse_args()
    AlignedPairs.move = a.move
    dev = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac, dev)
    ck = torch.load(ROOT / "runs" / a.run / "best.pt", map_location="cpu", weights_only=False)
    net = SiameseUNet(ck["args"]["encoder"], mode=ck["args"]["mode"])
    net.load_state_dict(ck["model"])
    net = net.to(dev).eval()
    out, shifts = {}, {}
    with torch.no_grad():
        for split in ("test", "hold"):
            items = list_pairs(split)
            out[split] = evaluate(net, items, dev, 2)
            seg_benchmark.Pairs = AlignedPairs          # evaluate() builds its dataset from this name
            out[f"{split}_{a.move}_aligned"] = evaluate(net, items, dev, 2)
            seg_benchmark.Pairs = Pairs
            print(split, {k: round(v, 4) for k, v in out[split].items()}, flush=True)
            print(f"{split}_{a.move}_aligned", {k: round(v, 4) for k, v in out[f"{split}_{a.move}_aligned"].items()}, flush=True)
    for split in (("test", "hold") if not (ROOT / "runs" / a.run / "pair_shifts.json").exists() else ()):
        ds = AlignedPairs(list_pairs(split), train=False)
        s = []
        for i in range(len(ds)):
            sp, pid = ds.items[i]
            pre = cv2.imread(str(XBD / sp / "images" / f"{pid}_pre_disaster.png"))[:, :, ::-1]
            post = cv2.imread(str(XBD / sp / "images" / f"{pid}_post_disaster.png"))[:, :, ::-1]
            _, (dx, dy, resp, ok) = align_pre(pre, post)
            s.append({"pair": pid, "dx": round(dx, 2), "dy": round(dy, 2), "response": round(resp, 3), "applied": bool(ok)})
        shifts[split] = s
        mags = np.array([np.hypot(x["dx"], x["dy"]) for x in s if x["applied"]])
        print(split, f"shift applied on {len(mags)}/{len(s)} pairs; median {np.median(mags):.1f} px, "
                     f"90th pct {np.percentile(mags, 90):.1f} px, max {mags.max():.1f} px", flush=True)
    d = ROOT / "runs" / a.run
    path = d / "aligned_metrics.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**prev, **out}, indent=2, default=float))
    (d / "pair_shifts.json").write_text(json.dumps(shifts))


if __name__ == "__main__":
    main()
