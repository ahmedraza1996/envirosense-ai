"""Damage map for one before/after image pair, with a trained model from runs/<run>/best.pt. No dataset needed.
The models folder is runs/ unless --models-dir or ENVIROSENSE_MODELS_DIR says otherwise.

  uv run python scripts/predict.py --pre demo_set/01_santa-rosa-wildfire/pre.jpg --post demo_set/01_santa-rosa-wildfire/post.jpg

Writes <out>/damage_map.png (after image with damage colours), <out>/damage_classes.png (class per pixel: 0 no building, 1 no damage,
2 minor, 3 major, 4 destroyed) and prints the share of building area per class. The two images must show the same area at about
0.3 to 1 m per pixel, as in xBD; images larger than 1024 px are processed in overlapping 1024 px windows.
Colours: green no damage, yellow minor, orange major, red destroyed.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from seg_benchmark import DMG_NAMES, MEAN, STD, SiameseUNet  # noqa: E402

COLOURS = np.array([[0, 0, 0], [60, 200, 60], [240, 230, 40], [255, 140, 0], [230, 30, 30]], np.uint8)   # RGB per class 0..4
WIN, STEP = 1024, 768


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(run, device, models_dir):
    path = Path(models_dir).expanduser()
    path = (path if path.is_absolute() else ROOT / path) / run / "best.pt"
    if not path.exists():
        sys.exit(f"no model at {path}: download the models first (sh scripts/get_models.sh), or set --models-dir")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    net = SiameseUNet(a["encoder"], mode=a["mode"], film=a.get("film", False), pretrained=False)
    net.load_state_dict(ck["model"])
    return net.to(device).eval()


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"cannot read {path}")
    return img[:, :, ::-1]


@torch.no_grad()
def predict(net, pre, post, device):
    """Building probability and damage probabilities, averaged over overlapping windows."""
    h, w = post.shape[:2]
    H, W = max(h, WIN), max(w, WIN)
    pad = lambda a: np.pad(a, ((0, H - h), (0, W - w), (0, 0)), mode="reflect")
    pre, post = pad(pre), pad(post)
    loc, dmg, n = np.zeros((H, W), np.float32), np.zeros((4, H, W), np.float32), np.zeros((H, W), np.float32)
    ys = sorted({*range(0, H - WIN + 1, STEP), H - WIN})
    xs = sorted({*range(0, W - WIN + 1, STEP), W - WIN})
    norm = lambda a: torch.from_numpy(((a.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())[None].to(device)
    for y in ys:
        for x in xs:
            sl = (slice(y, y + WIN), slice(x, x + WIN))
            l, d = net(norm(pre[sl]), norm(post[sl]))
            loc[sl] += torch.sigmoid(l[0]).cpu().numpy()
            dmg[:, sl[0], sl[1]] += torch.softmax(d[0], 0).cpu().numpy()
            n[sl] += 1
    return (loc / n)[:h, :w], (dmg / n)[:, :h, :w]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre", required=True, help="before-disaster image (PNG, JPEG or GeoTIFF)")
    ap.add_argument("--post", required=True, help="after-disaster image, same area and size")
    ap.add_argument("--run", default="S_r34_paired_mis", help="model folder under the models folder (default: the approved model)")
    ap.add_argument("--models-dir", default=os.environ.get("ENVIROSENSE_MODELS_DIR", "runs"),
                    help="folder holding one folder per model (default: runs/, or ENVIROSENSE_MODELS_DIR)")
    ap.add_argument("--out", default="predictions", help="output folder")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    a = ap.parse_args()

    pre, post = read_rgb(a.pre), read_rgb(a.post)
    if pre.shape != post.shape:
        pre = cv2.resize(np.ascontiguousarray(pre), post.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        print(f"before image resized to {post.shape[1]} x {post.shape[0]} to match the after image")
    device = pick_device(a.device)
    print(f"model {a.run} on {device}")
    loc, dmg = predict(load(a.run, device, a.models_dir), pre, post, device)
    cls = np.where(loc > 0.5, dmg.argmax(0) + 1, 0).astype(np.uint8)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    overlay = post.astype(np.float32) * 0.45
    on = cls > 0
    overlay[on] = overlay[on] * 0.3 + COLOURS[cls[on]] * 0.7
    cv2.imwrite(str(out / "damage_map.png"), overlay.astype(np.uint8)[:, :, ::-1])
    cv2.imwrite(str(out / "damage_classes.png"), cls)
    total = int(on.sum())
    print(f"building pixels: {total} of {cls.size} ({100 * total / cls.size:.1f}%)")
    for c, name in enumerate(DMG_NAMES, 1):
        k = int((cls == c).sum())
        print(f"  {name:13s} {100 * k / max(total, 1):5.1f}% of building area")
    print(f"wrote {out / 'damage_map.png'} and {out / 'damage_classes.png'}")


if __name__ == "__main__":
    main()
