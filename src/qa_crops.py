"""Visual QA of stored crops: for each class, a grid of random buildings (pre | post, footprint outline in red)."""
from pathlib import Path

import cv2
import numpy as np

from data import CLASS_NAMES, CROPS, load_index

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "crops_qa"
N = 24  # buildings per class


def outline(img, m):
    img = img.copy()
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (255, 0, 0), 1)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = load_index()
    pre, post, mask = (np.load(CROPS / f"{k}.npy", mmap_mode="r") for k in ("pre", "post", "mask"))
    rng = np.random.default_rng(0)
    for c, name in enumerate(CLASS_NAMES):
        rows = rng.choice(idx.row[(idx.label == c) & ~idx.empty_poly].to_numpy(), N, replace=False)
        tiles = []
        for r in rows:
            m = np.ascontiguousarray(mask[r])
            pair = np.concatenate([outline(pre[r], m), np.full((128, 4, 3), 255, np.uint8), outline(post[r], m)], 1)
            tiles.append(cv2.copyMakeBorder(pair, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        grid = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, N, 4)], 0)
        cv2.imwrite(str(OUT / f"{c}_{name}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("wrote", OUT / f"{c}_{name}.jpg")


if __name__ == "__main__":
    main()
