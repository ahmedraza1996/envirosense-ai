"""Train model A (post-only) or model B (paired) on one event-grouped fold.

Example:
  uv run python src/train.py --name A_r18_dev --model post --arch resnet18 --test-fold 3 --val-fold 4 --gpu 0
Selection uses the validation fold only. The test fold is scored only with --eval-test.
Outputs in runs/<name>/: config.json, log.jsonl, best.pt, val_metrics.json (+ test_* with --eval-test).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))  # keep downloaded weights in the project
# PyTorch 2.14 routes some ops (e.g. bmm outer products in the YOLO loss) to Triton kernels, which need a C
# compiler this server lacks; keep the standard CUDA kernels.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import CLASS_NAMES, ChunkedTrainStream, CropConfig, CropDataset, load_index, select_rows
from metrics import evaluate
from models import Paired, PostOnly


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model", choices=["post", "paired"], required=True)
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--fusion", default="concat_diff", choices=["concat", "concat_diff"])
    p.add_argument("--protocol", choices=["folds", "official"], default="folds")
    p.add_argument("--val-mode", choices=["pairs", "fold"], default="pairs",
                   help="folds protocol: validate on held-out pairs of training events, or on a held-out event fold")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-fold", type=int, default=3)
    p.add_argument("--val-fold", type=int, default=4)
    p.add_argument("--exclude-tier3", action="store_true")
    p.add_argument("--context", type=float, default=2.0)
    p.add_argument("--floor", type=float, default=48.0)
    p.add_argument("--size", type=int, default=96)
    p.add_argument("--no-mask", action="store_true")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--samples-per-epoch", type=int, default=100_000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--balance", type=float, default=0.5, help="sampling weight = class_count^-balance (0 = natural, 1 = equal)")
    p.add_argument("--loss-weight-power", type=float, default=0.0, help="class-weighted CE exponent (0 = unweighted)")
    p.add_argument("--subset", type=int, default=0, help="use only N random training buildings")
    p.add_argument("--val-max", type=int, default=0, help="cap validation buildings (random, fixed seed)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--chunk-rows", type=int, default=2048, help="contiguous crops read per chunk")
    p.add_argument("--chunks-in-buffer", type=int, default=4, help="chunks held in RAM per worker")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--gpu-mem-frac", type=float, default=0.6, help="hard cap on this process's share of GPU memory")
    p.add_argument("--min-free-ram-gb", type=float, default=2.0, help="stop cleanly if host available RAM drops below this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-test", action="store_true")
    return p.parse_args()


def provenance() -> dict:
    """Code version and exact command of this run, so every result can be traced and reproduced."""
    import subprocess
    import sys
    from datetime import datetime, timezone
    import hashlib
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    splits = ROOT / "configs" / "pair_splits.csv"      # the frozen assignment of every pair to train / validation / test: its hash proves which split was used
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty_src": bool(git("status", "--porcelain", "src")),
            "splits_sha256": hashlib.sha256(splits.read_bytes()).hexdigest() if splits.exists() else None,
            "command": " ".join(sys.argv), "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}


def available_ram_gb() -> float:
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("MemAvailable")) / 2**20


class LowMemory(RuntimeError):
    pass


def check_ram(limit_gb: float):
    """Server safety: abort this job (not the machine) before host RAM runs out."""
    free = available_ram_gb()
    if free < limit_gb:
        raise LowMemory(f"host available RAM {free:.1f} GB < {limit_gb} GB, stopping to protect the server")


@torch.no_grad()
def predict(model, loader, device, paired):
    model.eval()
    probs, rows = [], []
    for b in loader:
        post = b["post"].to(device, non_blocking=True)
        pre = b["pre"].to(device, non_blocking=True) if paired else None
        probs.append(F.softmax(model(post, pre), 1).cpu())
        rows.append(b["row"])
    return torch.cat(probs).numpy(), torch.cat(rows).numpy()


def short(m):
    return {"macro_f1": round(m["macro_f1"], 4), **{k: round(v["f1"], 4) for k, v in m["per_class"].items()}}


def main():
    a = parse()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)

    idx = load_index()
    y, events = idx.label.to_numpy(), idx.disaster.to_numpy()
    usable = (idx.label >= 0) & ~idx.empty_poly
    if a.protocol == "official":  # in-distribution benchmark: same events in train, val and test
        train_split = ["train"] if a.exclude_tier3 else ["train", "tier3"]
        train_rows = idx.row[usable & idx.official_split.isin(train_split)].to_numpy()
        val_rows = idx.row[usable & (idx.official_split == "test")].to_numpy()
        test_rows = idx.row[usable & (idx.official_split == "hold")].to_numpy()
    elif a.val_mode == "pairs":  # unseen-event test fold; validation = held-out pairs of the training events
        train_rows = select_rows(idx, set(range(5)) - {a.test_fold}, a.exclude_tier3)
        pairs = np.sort(idx.pair_id.iloc[train_rows].unique())
        val_pairs = set(np.random.default_rng(a.seed).choice(pairs, int(len(pairs) * a.val_frac), replace=False))
        in_val = idx.pair_id.iloc[train_rows].isin(val_pairs).to_numpy()
        train_rows, val_rows = train_rows[~in_val], train_rows[in_val]
        test_rows = select_rows(idx, [a.test_fold])
    else:  # validation on a separate held-out event fold
        train_rows = select_rows(idx, set(range(5)) - {a.test_fold, a.val_fold}, a.exclude_tier3)
        val_rows, test_rows = select_rows(idx, [a.val_fold]), select_rows(idx, [a.test_fold])
    if a.subset:
        train_rows = rng.choice(train_rows, min(a.subset, len(train_rows)), replace=False)
    if a.val_max and len(val_rows) > a.val_max:
        val_rows = rng.choice(val_rows, a.val_max, replace=False)

    cfg = CropConfig(a.context, a.floor, a.size, not a.no_mask)
    paired = a.model == "paired"
    counts = np.bincount(y[train_rows], minlength=4)
    weights = (counts.astype(float) ** -a.balance)[y[train_rows]]

    def loader(ds, **kw):
        return DataLoader(ds, batch_size=a.bs, num_workers=a.workers, pin_memory=True, **kw)

    stream = ChunkedTrainStream(CropDataset(idx, train_rows, cfg, paired, train=not a.no_aug), weights,
                                a.samples_per_epoch, a.chunk_rows, a.chunks_in_buffer, a.seed)
    train_dl = loader(stream, drop_last=True)
    val_rows = np.sort(val_rows)  # ascending rows = near-sequential disk reads
    val_dl = loader(CropDataset(idx, val_rows, cfg, paired, train=False), persistent_workers=a.workers > 0)

    check_ram(a.min_free_ram_gb)
    device = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac, device)
    torch.backends.cudnn.benchmark = True
    in_ch = 4 if cfg.use_mask else 3
    model = (Paired(a.arch, in_ch, a.fusion) if paired else PostOnly(a.arch, in_ch)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * (a.samples_per_epoch // a.bs)
    warm = max(1, min(500, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    cw = None
    if a.loss_weight_power:
        cw = torch.as_tensor((counts.sum() / (4 * counts)) ** a.loss_weight_power, dtype=torch.float32, device=device)

    (out / "config.json").write_text(json.dumps(
        {**vars(a), **provenance(), "n_train": len(train_rows), "n_val": len(val_rows), "n_test": len(test_rows),
         "train_class_counts": dict(zip(CLASS_NAMES, counts.tolist()))}, indent=2))
    print(f"train {len(train_rows)} | val {len(val_rows)} | test {len(test_rows)} | train classes {counts.tolist()}", flush=True)

    best = -1.0
    with open(out / "log.jsonl", "a") as log:
        for ep in range(a.epochs):
            model.train()
            stream.set_epoch(ep)
            t0, total, n = time.time(), 0.0, 0
            for b in train_dl:
                post = b["post"].to(device, non_blocking=True)
                pre = b["pre"].to(device, non_blocking=True) if paired else None
                lab = b["label"].to(device, non_blocking=True)
                loss = F.cross_entropy(model(post, pre), lab, weight=cw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(lab)
                n += len(lab)
                if n % (200 * a.bs) == 0:
                    check_ram(a.min_free_ram_gb)
            secs = time.time() - t0
            probs, rows = predict(model, val_dl, device, paired)
            m = evaluate(probs, y[rows], events[rows])
            rec = {"epoch": ep, "train_loss": round(total / n, 4), "train_s": round(secs), "img_per_s": round(n / secs),
                   "gpu_peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                   "ram_avail_gb": round(available_ram_gb(), 1), "val": short(m)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if m["macro_f1"] > best:
                best = m["macro_f1"]
                torch.save({"model": model.state_dict(), "epoch": ep, "args": vars(a)}, out / "best.pt")
                (out / "val_metrics.json").write_text(json.dumps(m, indent=2))

    if a.eval_test:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
        probs, rows = predict(model, loader(CropDataset(idx, np.sort(test_rows), cfg, paired, train=False)), device, paired)
        m = evaluate(probs, y[rows], events[rows])
        (out / "test_metrics.json").write_text(json.dumps(m, indent=2))
        pd.DataFrame({"row": rows, "label": y[rows], **{f"p{c}": probs[:, c] for c in range(4)}}).to_parquet(
            out / "test_predictions.parquet")
        print("test", json.dumps(short(m)), flush=True)


if __name__ == "__main__":
    main()
