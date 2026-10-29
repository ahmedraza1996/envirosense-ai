"""Dataset over the stored crops (see build_crops.py) with crop settings applied at load time.

A training crop is a square window of max(context * building side, floor) native pixels around the building,
cut from the stored wide crop and resized to `size`. Pre and post receive the same geometric transform.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parents[1]
CROPS = ROOT / "data" / "xbd_crops"
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
CLASS_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


@dataclass
class CropConfig:
    context: float = 2.0      # window = context x building longest side ...
    floor: float = 48.0       # ... but at least this many native pixels
    size: int = 96            # output side in pixels
    use_mask: bool = True     # append footprint mask as a 4th channel


def load_index() -> pd.DataFrame:
    return pd.read_parquet(CROPS / "index.parquet")


def select_rows(idx: pd.DataFrame, folds, exclude_tier3: bool = False) -> np.ndarray:
    keep = idx.fold.isin(folds) & (idx.label >= 0) & ~idx.empty_poly
    if exclude_tier3:
        keep &= idx.official_split != "tier3"
    return idx.row[keep].to_numpy()


def crop_box(side: float, win: float, cfg: CropConfig, store: int, rng=None):
    """Crop box (in stored pixels) shared by pre and post. With rng: training jitter imitating imperfect footprints."""
    k = min(max(cfg.context * side, cfg.floor) / win * store, store)
    cx = cy = store / 2
    if rng is not None:
        k = min(k * rng.uniform(0.9, 1.1), store)
        cx += rng.uniform(-0.05, 0.05) * k
        cy += rng.uniform(-0.05, 0.05) * k
    x0 = int(round(np.clip(cx - k / 2, 0, store - k)))
    y0 = int(round(np.clip(cy - k / 2, 0, store - k)))
    return x0, y0, int(round(k))


def prep_image(img, x0, y0, k, cfg: CropConfig, flip=False, rot=0, rng=None, is_mask=False):
    """Cut the box, resize to cfg.size, normalise. With rng: photometric jitter (lighting differs between dates)."""
    out = cv2.resize(np.ascontiguousarray(img[y0:y0 + k, x0:x0 + k]), (cfg.size, cfg.size),
                     interpolation=cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR)
    if flip:
        out = out[:, ::-1]
    out = np.rot90(out, rot)
    if is_mask:
        return out.astype(np.float32)[None]
    out = out.astype(np.float32)
    if rng is not None:
        out = out * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
    return ((out - MEAN) / STD).transpose(2, 0, 1)


def model_input(post_img, pre_img, mask_img, side, win, cfg: CropConfig, store: int, paired: bool) -> dict:
    """Evaluation-time model input for one stored crop (128 px wide window): the same path as CropDataset(train=False).
    Used by the app so it runs exactly the preprocessing behind the reported results."""
    x0, y0, k = crop_box(side, win, cfg, store)
    post = prep_image(post_img, x0, y0, k, cfg)
    m = prep_image(mask_img, x0, y0, k, cfg, is_mask=True) if cfg.use_mask else None
    out = {"post": torch.from_numpy(np.concatenate([post, m]) if m is not None else post.copy())}
    if paired:
        pre = prep_image(pre_img, x0, y0, k, cfg)
        out["pre"] = torch.from_numpy(np.concatenate([pre, m]) if m is not None else pre.copy())
    return out


class CropDataset(Dataset):
    def __init__(self, idx: pd.DataFrame, rows: np.ndarray, cfg: CropConfig, paired: bool, train: bool):
        self.rows, self.cfg, self.paired, self.train = rows, cfg, paired, train
        self.label = idx.label.to_numpy()
        self.side = idx.side_px.to_numpy(np.float32)
        self.win = idx.win_px.to_numpy(np.float32)
        self.store = json.loads((CROPS / "meta.json").read_text())["store_size"]
        self._arr = None

    def __len__(self):
        return len(self.rows)

    def _arrays(self):
        if self._arr is None:  # opened lazily so each worker process gets its own memmap
            self._arr = {k: np.load(CROPS / f"{k}.npy", mmap_mode="r") for k in ("pre", "post", "mask")}
        return self._arr

    def _geometry(self, r, rng):
        return crop_box(self.side[r], self.win[r], self.cfg, self.store, rng if self.train else None)

    def _prep(self, img, x0, y0, k, flip, rot, rng, is_mask=False):
        return prep_image(img, x0, y0, k, self.cfg, flip, rot, rng if self.train else None, is_mask)

    def make_item(self, r, post_img, pre_img, mask_img, rng=None):
        rng = rng if rng is not None else (np.random.default_rng() if self.train else None)
        x0, y0, k = self._geometry(r, rng)
        flip = bool(self.train and rng.random() < 0.5)
        rot = int(rng.integers(4)) if self.train else 0
        chans = lambda img: self._prep(img, x0, y0, k, flip, rot, rng)
        post = chans(post_img)
        m = self._prep(mask_img, x0, y0, k, flip, rot, rng, is_mask=True) if self.cfg.use_mask else None
        item = {"post": torch.from_numpy(np.concatenate([post, m]) if m is not None else post.copy()),
                "label": int(self.label[r]), "row": r}
        if self.paired:
            pre = chans(pre_img)
            item["pre"] = torch.from_numpy(np.concatenate([pre, m]) if m is not None else pre.copy())
        return item

    def __getitem__(self, i):
        """Random access; fine for evaluation, where rows are read in ascending (near-sequential) order."""
        r = int(self.rows[i])
        a = self._arrays()
        return self.make_item(r, a["post"][r], a["pre"][r] if self.paired else None, a["mask"][r])


class ChunkedTrainStream(IterableDataset):
    """Class-balanced training stream that reads crops in contiguous chunks.

    On this VM's network disk, random reads give ~50 crops/s and sequential reads ~5,000/s. Each worker therefore
    loads a few random contiguous chunks into RAM (bounded: chunk_rows x chunks_in_buffer crops), draws
    class-weighted samples from the training rows inside them, then moves to fresh chunks.
    """

    def __init__(self, base: CropDataset, row_weights: np.ndarray, samples_per_epoch: int,
                 chunk_rows: int = 2048, chunks_in_buffer: int = 4, seed: int = 0):
        self.base, self.samples_per_epoch = base, samples_per_epoch
        self.rows = np.sort(base.rows)
        self.w = row_weights[np.argsort(base.rows)]
        self.chunk_rows, self.chunks_in_buffer, self.seed, self.epoch = chunk_rows, chunks_in_buffer, seed, 0
        starts = np.arange(0, int(self.rows.max()) + 1, chunk_rows)
        self.starts = starts[np.diff(np.searchsorted(self.rows, np.r_[starts, starts[-1] + chunk_rows])) > 0]
        # Draw at least 0.5 samples per buffered row: a buffer costs ~1 GB of sequential reading, so taking only
        # a handful of samples from it would leave the loader I/O-bound.
        self.draws_per_row = max(samples_per_epoch / len(self.rows), 0.5)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng([self.seed, self.epoch, wid])
        a = self.base._arrays()
        quota, done = self.samples_per_epoch // nw, 0
        while done < quota:
            picked = np.sort(rng.choice(self.starts, min(self.chunks_in_buffer, len(self.starts)), replace=False))
            rows, w, buf = [], [], []
            for s in picked:
                e = s + self.chunk_rows
                lo, hi = np.searchsorted(self.rows, [s, e])
                part = {k: np.asarray(a[k][s:e]) for k in (("post", "pre", "mask") if self.base.paired else ("post", "mask"))}
                buf += [(part, r - s) for r in self.rows[lo:hi]]
                rows.append(self.rows[lo:hi]); w.append(self.w[lo:hi])
            rows, w = np.concatenate(rows), np.concatenate(w)
            k = min(max(1, int(round(len(rows) * self.draws_per_row))), quota - done)
            for j in rng.choice(len(rows), size=k, p=w / w.sum()):
                part, i = buf[j]
                yield self.base.make_item(int(rows[j]), part["post"][i], part["pre"][i] if self.base.paired else None,
                                          part["mask"][i], rng)
            done += k
