"""xView2-style full-image benchmark: Siamese U-Net (ResNet-34) on the original xBD images and target masks.

Mirrors the single-model core of the 1st-place solution as simplified by Gerard et al. (arXiv 2401.17271):
one ImageNet-pretrained U-Net applied to pre and post images with shared weights, decoder features
concatenated, a 1x1 head with 5 outputs (building localization + 4 damage classes).
Training on random 512 crops of the 1024 images; inference on full 1024 images.
Split (comparable with Gerard et al.): train + tier3 minus 10% of pairs for checkpoint selection; report on the
official test split, plus hold. Scoring follows DIUx-xView/xView2_scoring exactly.

  uv run python src/seg_benchmark.py --name S_r34 --gpu 0 [--mode post] [--eval-test]

Event-held-out evaluation (--holdout-fold k): train on every pair of every event outside fold k (all four xBD subsets), score the pairs of fold k per event.
Over the five folds every pair is scored once by a model that never saw its event (src/oof_report.py pools them). --film adds the hazard-type conditioning of
Hafner et al. 2025 (DisasterAdaptiveNet): a feature-wise linear modulation of the post-image features by the hazard type of the event.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
# PyTorch 2.14 routes some ops to Triton kernels that need a C compiler this server lacks.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

import augment  # noqa: E402

XBD = ROOT / "data" / "xbd"                   # --data-root replaces it (main); the defaults keep the original paths
SPLITS = ROOT / "configs" / "pair_splits.csv"  # --splits replaces it
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
DMG_NAMES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
cv2.setNumThreads(1)


PERILS = ["unknown", "fire", "flooding", "wind", "volcano", "earthquake", "tsunami"]   # index 0: hazard not given


def pair_info():
    """pair_id -> (disaster, peril index, fold, official split) from configs/pair_splits.csv or --splits (hazard type = its disaster_type)."""
    import pandas as pd
    d = pd.read_csv(SPLITS)
    return {r.pair_id: (r.disaster, PERILS.index(r.disaster_type), int(r.fold), r.official_split) for r in d.itertuples()}


def peril_batch(pids, info, device, drop=0.0, seen=None):
    """Hazard index per pair. drop: share replaced by 'unknown' (training, so the model also works without the hazard);
    seen: hazards present in the training pool, any other is given as 'unknown' (an embedding never trained would be noise)."""
    v = [info[p][1] if p in info else 0 for p in pids]
    if seen is not None:
        v = [x if x in seen else 0 for x in v]
    if drop > 0:
        v = [0 if np.random.random() < drop else x for x in v]
    return torch.tensor(v, dtype=torch.long, device=device)


def list_pairs(split):
    return sorted((split, p.name[: -len("_pre_disaster.png")]) for p in (XBD / split / "images").glob("*_pre_disaster.png"))


def misalign(img, rng, max_px, max_deg, max_scale):
    """Random registration error for the pre image: each of translation, rotation and zoom about the tile centre is
    applied with probability 1/2 (at least one). Used in training only, so the model also sees pairs that are not
    perfectly registered, as real before/after captures never are."""
    use = rng.random(3) < 0.5
    if not use.any():
        use[rng.integers(3)] = True
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-max_deg, max_deg) if use[1] else 0.0,
                                1 + (rng.uniform(-max_scale, max_scale) if use[2] else 0.0))
    if use[0]:
        m[:, 2] += rng.uniform(-max_px, max_px, 2)
    border = cv2.BORDER_REFLECT if rng.random() < 0.5 else cv2.BORDER_CONSTANT   # constant: uncovered ground is empty
    return cv2.warpAffine(np.ascontiguousarray(img), m, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)


class Pairs(Dataset):
    def __init__(self, items, crop=512, train=True, mis=None, aug=None):
        """mis = (probability, max px, max degrees, max zoom fraction) of a random pre-image misregistration, or None.
        aug = an augment.AugConfig (any-angle rotation, flip, zoom, pre-only perspective, colour; the masks follow the images), or None for the
        original flip / quarter-turn / brightness augmentation."""
        self.items, self.crop, self.train, self.mis, self.aug = items, crop, train, mis, aug
        self.root = XBD     # the dataset root when the set is made (travels with it to the loader workers)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        split, pid = self.items[i]
        load = lambda name, flag=cv2.IMREAD_COLOR: cv2.imread(str(self.root / split / name), flag)
        pre = load(f"images/{pid}_pre_disaster.png")[:, :, ::-1]
        post = load(f"images/{pid}_post_disaster.png")[:, :, ::-1]
        loc = load(f"targets/{pid}_pre_disaster_target.png", cv2.IMREAD_UNCHANGED)
        dmg = load(f"targets/{pid}_post_disaster_target.png", cv2.IMREAD_UNCHANGED)
        if self.train:
            rng = np.random.default_rng()
            if self.mis and rng.random() < self.mis[0]:
                pre = misalign(pre, rng, *self.mis[1:])
            if self.aug is not None:
                pre, post, loc, dmg = augment.apply(pre, post, loc, dmg, augment.sample(self.aug, rng, self.crop), self.crop, rng)
            else:
                y, x = rng.integers(0, 1024 - self.crop + 1, 2)
                sl = (slice(y, y + self.crop), slice(x, x + self.crop))
                pre, post, loc, dmg = pre[sl], post[sl], loc[sl], dmg[sl]
                k, flip = int(rng.integers(4)), rng.random() < 0.5
                geo = lambda a: np.rot90(a[:, ::-1] if flip else a, k)
                pre, post, loc, dmg = map(geo, (pre, post, loc, dmg))
                jitter = lambda a: a.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)
                pre, post = jitter(pre), jitter(post)
        norm = lambda a: torch.from_numpy(((np.asarray(a, np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())
        return norm(pre), norm(post), torch.from_numpy((np.asarray(loc) > 0).astype(np.float32)), \
            torch.from_numpy(np.asarray(dmg).astype(np.int64)), pid


class PerilFiLM(nn.Module):
    """Feature-wise linear modulation (Perez et al. 2018) of the post-image features by hazard type, as in DisasterAdaptiveNet (Hafner et al. 2025):
    z' = gamma(e) * z + beta(e) per channel, e the learned embedding of the hazard. The last layers start at zero, so gamma = 1 and beta = 0 at the start
    and the network begins as the unconditioned one (a checkpoint without conditioning loads and trains on)."""

    def __init__(self, n, dim, hidden=64):
        super().__init__()
        self.embed = nn.Embedding(n, hidden)
        mlp = lambda: nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        self.gamma, self.beta = mlp(), mlp()
        for m in (self.gamma[-1], self.beta[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, z, peril):
        e = self.embed(peril)
        return z * (1 + self.gamma(e))[:, :, None, None] + self.beta(e)[:, :, None, None]


class SiameseUNet(nn.Module):
    """One U-Net, three ways of seeing the images:
    post   - post image only (3 channels)
    early  - pre and post stacked as one 6-channel input to a single U-Net (early fusion)
    paired - the same U-Net applied to pre and post separately, features concatenated (Siamese)
    """

    def __init__(self, encoder="resnet34", feat=16, mode="paired", film=False, pretrained=True):
        super().__init__()
        self.mode = mode
        self.unet = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None, classes=feat, in_channels=6 if mode == "early" else 3)
        self.head = nn.Conv2d(feat * (2 if mode == "paired" else 1), 5, 1)
        if film and mode != "paired":
            raise ValueError("hazard conditioning is defined for the paired (Siamese) mode")
        self.film = PerilFiLM(len(PERILS), feat) if film else None

    def forward(self, pre, post, peril=None):
        """peril: hazard index per pair (PERILS); None means 'unknown'. Ignored by a network built without film."""
        if self.mode == "paired":
            f = F.relu(self.unet(torch.cat([pre, post])))
            f_pre, f_post = f.chunk(2)
            if self.film is not None:
                f_post = self.film(f_post, torch.zeros(len(pre), dtype=torch.long, device=pre.device) if peril is None else peril)
            f = torch.cat([f_pre, f_post], dim=1)
        elif self.mode == "early":
            f = F.relu(self.unet(torch.cat([pre, post], dim=1)))
        else:
            f = F.relu(self.unet(post))
        out = self.head(f)
        return out[:, 0], out[:, 1:]  # localization logit, 4 damage logits


def dice_loss(prob, target, eps=1.0):
    inter = (prob * target).sum()
    return 1 - (2 * inter + eps) / (prob.sum() + target.sum() + eps)


def loss_fn(loc_logit, dmg_logit, loc_t, dmg_t, class_w, dice_mode="all"):
    l_loc = F.binary_cross_entropy_with_logits(loc_logit, loc_t) + dice_loss(torch.sigmoid(loc_logit), loc_t)
    target = dmg_t - 1  # 0..3 on damage-labelled building pixels, -1 elsewhere (ignored)
    l_ce = F.cross_entropy(dmg_logit, target.clamp(min=0), weight=class_w, reduction="none")
    m = (target >= 0).float()
    l_dmg = (l_ce * m).sum() / m.sum().clamp(min=1)
    if m.sum() > 0:
        p = torch.softmax(dmg_logit, 1)
        onehot = F.one_hot(target.clamp(min=0), 4).permute(0, 3, 1, 2).float()
        if dice_mode == "present":  # only classes present in this batch; absent ones add a fixed floor and push rare classes down
            present = [c for c in range(4) if onehot[:, c].mul(m).sum() > 0]
            l_dmg = l_dmg + sum(dice_loss(p[:, c] * m, onehot[:, c] * m) for c in present) / len(present)
        else:
            l_dmg = l_dmg + sum(dice_loss(p[:, c] * m, onehot[:, c] * m) for c in range(4)) / 4
    return l_loc + l_dmg


class XView2Score:
    """Accumulates TP/FP/FN exactly as DIUx-xView/xView2_scoring/xview2_metrics.py."""

    def __init__(self):
        self.loc = np.zeros(3, np.int64)
        self.dmg = np.zeros((4, 3), np.int64)

    @staticmethod
    def tpfpfn(pred, targ, c):
        return np.array([((pred == c) & (targ == c)).sum(), ((pred == c) & (targ != c)).sum(),
                         ((pred != c) & (targ == c)).sum()])

    def merge(self, other):
        self.loc += other.loc
        self.dmg += other.dmg
        return self

    def counts(self):
        return {"loc": self.loc.tolist(), "dmg": self.dmg.tolist()}

    @classmethod
    def from_counts(cls, c):
        s = cls()
        s.loc, s.dmg = np.array(c["loc"], np.int64), np.array(c["dmg"], np.int64)
        return s

    def add(self, loc_pred, dmg_pred, loc_t, dmg_t):
        lp, lt = (loc_pred > 0).astype(np.uint8), (loc_t > 0).astype(np.uint8)
        self.loc += self.tpfpfn(lp, lt, 1)
        dp = dmg_pred * lp                      # damage only credited where a building is predicted
        on = dmg_t > 0                          # damage scored only on target building pixels
        for c in range(1, 5):
            self.dmg[c - 1] += self.tpfpfn(dp[on], dmg_t[on], c)

    @staticmethod
    def f1(tp, fp, fn):
        if tp == 0:
            return 0.0
        p, r = tp / (tp + fp), tp / (tp + fn)
        return 2 * p * r / (p + r)

    def result(self):
        lf1 = self.f1(*self.loc)
        f1s = [self.f1(*r) for r in self.dmg]
        df1 = len(f1s) / sum((x + 1e-6) ** -1 for x in f1s)
        return {"score": 0.3 * lf1 + 0.7 * df1, "loc_f1": lf1, "dmg_f1": df1,
                **{n: f for n, f in zip(DMG_NAMES, f1s)}}


@torch.no_grad()
def evaluate(model, items, device, workers, tta=False, info=None, seen=None):
    """Whole-set xView2 score. With a conditioned network and info, the hazard of each pair is given (seen: hazards present in training)."""
    model.eval()
    dl = DataLoader(Pairs(items, train=False), batch_size=2, num_workers=workers)
    sc = XView2Score()
    for pre, post, loc_t, dmg_t, pids in dl:
        pre, post = pre.to(device), post.to(device)
        peril = peril_batch(pids, info, device, seen=seen) if info is not None and model.film is not None else None
        loc_logit, dmg_logit = model(pre, post, peril)
        if tta:  # average over horizontal flip
            l2, d2 = model(pre.flip(-1), post.flip(-1), peril)
            loc_logit = (loc_logit + l2.flip(-1)) / 2
            dmg_logit = (dmg_logit.softmax(1) + d2.flip(-1).softmax(1)) / 2
        lp = (torch.sigmoid(loc_logit) > 0.5).cpu().numpy()
        dp = (dmg_logit.argmax(1) + 1).cpu().numpy()
        for b in range(len(lp)):
            sc.add(lp[b], dp[b], loc_t[b].numpy(), dmg_t[b].numpy())
    model.train()
    return sc.result()


@torch.no_grad()
def evaluate_events(model, items, device, workers, info, seen):
    """Score held-out pairs per event. With a conditioned network, twice: hazard given (only where the hazard occurs in the training pool; otherwise
    'unknown') and hazard unknown. Returns {mode: {disaster: XView2Score}}."""
    model.eval()
    modes = ("given", "unknown") if model.film is not None else ("given",)
    scores = {m: {} for m in modes}
    for pre, post, loc_t, dmg_t, pids in DataLoader(Pairs(items, train=False), batch_size=2, num_workers=workers):
        pre, post = pre.to(device), post.to(device)
        for m in modes:
            peril = peril_batch(pids, info, device, seen=seen) if m == "given" else None
            loc_logit, dmg_logit = model(pre, post, peril)
            lp = (torch.sigmoid(loc_logit) > 0.5).cpu().numpy()
            dp = (dmg_logit.argmax(1) + 1).cpu().numpy()
            for b, pid in enumerate(pids):
                scores[m].setdefault(info[pid][0], XView2Score()).add(lp[b], dp[b], loc_t[b].numpy(), dmg_t[b].numpy())
    model.train()
    return scores


def holdout_record(model, held_items, device, workers, info, seen, fold, n_train):
    """Per-event and pooled xView2 counts and scores of the held-out fold (what runs/<name>/fold_metrics.json holds)."""
    rec = {"fold": fold, "film": model.film is not None, "perils_in_training": sorted(PERILS[i] for i in seen),
           "n_train": n_train, "n_pairs": len(held_items), "modes": {}}
    peril_of_event = {v[0]: PERILS[v[1]] for v in info.values()}
    for m, per_event in evaluate_events(model, held_items, device, workers, info, seen).items():
        tot = XView2Score()
        for sc in per_event.values():
            tot.merge(sc)
        rec["modes"][m] = {"overall": {**tot.result(), **tot.counts()},
                           "events": {ev: {**sc.result(), **sc.counts(), "peril": peril_of_event[ev]} for ev, sc in per_event.items()}}
        print(f"fold {fold} [{m}]", json.dumps({k: round(v, 4) for k, v in tot.result().items()}), flush=True)
    return rec


def provenance() -> dict:
    """Code version and exact command of this run, so every result can be traced and reproduced."""
    import subprocess
    import sys
    from datetime import datetime, timezone
    import hashlib
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    splits = SPLITS                                    # the frozen assignment of every pair to train / validation / test: its hash proves which split was used
    rec = {"git_commit": git("rev-parse", "HEAD"), "git_dirty_src": bool(git("status", "--porcelain", "src")),
           "splits_sha256": hashlib.sha256(splits.read_bytes()).hexdigest() if splits.exists() else None,
           "command": " ".join(sys.argv), "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
    if os.environ.get("ENVIROSENSE_DATA_MANIFEST"):   # set by the application's training runner: the manifest of the approved dataset
        rec["data_manifest_sha256"] = os.environ["ENVIROSENSE_DATA_MANIFEST"]
    return rec


def available_ram_gb():
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("MemAvailable")) / 2**20


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--mode", choices=["post", "early", "paired"], default="post")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"], default="cosine",
                   help="both start with a 500-step linear warm-up")
    p.add_argument("--dice", choices=["all", "present"], default="all", help="damage Dice over all 4 classes or only those in the batch")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="0 = one pass over training pairs")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--gpu-mem-frac", type=float, default=0.6)
    p.add_argument("--min-free-ram-gb", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--misalign-p", type=float, default=0.0,
                   help="share of training pairs whose pre image gets a random shift / rotation / zoom against post and labels")
    p.add_argument("--misalign-px", type=float, default=24.0)
    p.add_argument("--misalign-deg", type=float, default=4.0)
    p.add_argument("--misalign-scale", type=float, default=0.04)
    p.add_argument("--class-boost", default="1,1,1,1",
                   help="extra multipliers on the inverse-frequency damage class weights (no, minor, major, destroyed)")
    p.add_argument("--aug", choices=["none", "robust", "colour"], default="none",
                   help="robust: rotation by any angle, flip, zoom, a pre-only perspective warp and independent colour changes of pre and post, with the masks following the "
                        "images (src/augment.py); colour: the original geometry plus independent colour changes of pre and post; none: the original flip / quarter-turn / brightness augmentation")
    p.add_argument("--aug-strength", type=float, default=1.0, help="scale of the colour, zoom and perspective ranges of --aug robust")
    p.add_argument("--film", action="store_true", help="hazard-type conditioning (FiLM on the post-image features), paired mode only")
    p.add_argument("--peril-dropout", type=float, default=0.2, help="with --film: share of training pairs whose hazard is given as 'unknown'")
    p.add_argument("--holdout-fold", type=int, default=-1,
                   help="event-held-out run: train on every pair outside this fold of configs/pair_splits.csv (all subsets), score the fold per event")
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--data-root", default="data/xbd", help="xBD-layout dataset (<split>/images, labels, targets); relative paths are under the project root")
    p.add_argument("--splits", default="configs/pair_splits.csv", help="pair_id -> disaster, hazard type, fold, official split (CSV); relative to the project root")
    p.add_argument("--resume", default="", help="last.pt of an earlier run: continue from its weights and optimizer state; "
                   "--epochs then counts the additional epochs, with a fresh warm-up and cosine cycle starting at --lr")
    p.add_argument("--cycle-offset", type=int, default=0,
                   help="with --resume from this run's own last.pt after an interruption: epochs of the --epochs cosine cycle already done, "
                   "so the schedule continues where it stopped (no new warm-up) and only the remaining epochs run")
    a = p.parse_args()
    global XBD, SPLITS
    XBD, SPLITS = ROOT / a.data_root, ROOT / a.splits      # an absolute path stays as given

    # Multi-GPU: launched with torchrun, one process per GPU; --bs is the global batch, split across GPUs.
    distributed = "LOCAL_RANK" in os.environ
    rank, world = (int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])) if distributed else (0, 1)
    gpu = int(os.environ["LOCAL_RANK"]) if distributed else a.gpu
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    if distributed:
        import datetime
        torch.distributed.init_process_group("nccl", timeout=datetime.timedelta(minutes=60))
    main_proc = rank == 0

    torch.manual_seed(a.seed)
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    info = pair_info()
    if a.holdout_fold >= 0:
        pool = sorted((v[3], pid) for pid, v in info.items() if v[2] != a.holdout_fold)
        held_items = sorted((v[3], pid) for pid, v in info.items() if v[2] == a.holdout_fold)
    else:
        pool = list_pairs("train") + list_pairs("tier3")
    seen = {info[pid][1] for _, pid in pool}
    rng = np.random.default_rng(a.seed)
    val_idx = set(rng.choice(len(pool), int(0.1 * len(pool)), replace=False).tolist())
    train_items = [x for i, x in enumerate(pool) if i not in val_idx]
    val_items = [x for i, x in enumerate(pool) if i in val_idx]

    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac, device)
    torch.backends.cudnn.benchmark = True
    net = SiameseUNet(a.encoder, mode=a.mode, film=a.film)
    if distributed:  # BatchNorm statistics over the global batch, so results match single-GPU training
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
    net = net.to(device)
    start_epoch, resume_ck = 0, None
    if a.resume:
        resume_ck = torch.load(ROOT / a.resume, map_location=device, weights_only=False)
        net.load_state_dict(resume_ck["model"])
        start_epoch = resume_ck["epoch"] + 1
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[gpu]) if distributed else net
    # inverse class frequency over damage-labelled buildings (audit counts), normalised to mean 1
    counts = np.array([313033, 36860, 29904, 31560], np.float64)
    class_w = torch.tensor(counts.sum() / (4 * counts) * np.array(a.class_boost.split(","), np.float64),
                           dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    if resume_ck is not None:
        opt.load_state_dict(resume_ck["opt"])   # moments only: the old cycle ended at lr 0, so set the new cycle's lr explicitly
        for g in opt.param_groups:
            g["lr"] = a.lr
            g.pop("initial_lr", None)
        del resume_ck
    mis = (a.misalign_p, a.misalign_px, a.misalign_deg, a.misalign_scale) if a.misalign_p > 0 else None
    train_ds = Pairs(train_items, a.crop, True, mis, augment.AugConfig.preset(a.aug, a.aug_strength))
    sampler = torch.utils.data.DistributedSampler(train_ds, seed=a.seed, drop_last=True) if distributed else None
    dl = DataLoader(train_ds, batch_size=a.bs // world, shuffle=sampler is None, sampler=sampler,
                    num_workers=a.workers, drop_last=True, pin_memory=True, persistent_workers=True)
    steps_per_epoch = a.max_steps_per_epoch or len(dl)
    total = a.epochs * steps_per_epoch
    decay = (lambda s: 0.5 * (1 + math.cos(math.pi * s / total))) if a.lr_schedule == "cosine" else (lambda s: 1.0)
    off = a.cycle_offset * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + off + 1) / 500) * decay(s + off))
    if main_proc:
        (out / "config.json").write_text(json.dumps(
            {**vars(a), **provenance(), "world_size": world, "n_train": len(train_items), "n_val": len(val_items)}, indent=2))
        print(f"train {len(train_items)} pairs | val {len(val_items)} | {steps_per_epoch} steps/epoch | "
              f"{world} GPU(s), global batch {a.bs}" + (f" | resumed from {a.resume} at epoch {start_epoch}" if a.resume else ""), flush=True)

    best = -1.0
    if a.cycle_offset and (out / "log.jsonl").exists():   # interrupted run: best.pt must only be replaced by a better checkpoint
        best = max([json.loads(l)["val"]["score"] for l in (out / "log.jsonl").read_text().splitlines() if '"val"' in l] or [-1.0])
    end_ep = start_epoch + a.epochs - a.cycle_offset
    log = open(out / "log.jsonl", "a") if main_proc else None
    if True:
        for ep in range(start_epoch, end_ep):
            if sampler is not None:
                sampler.set_epoch(ep)
            t0, tot, n = time.time(), 0.0, 0
            for step, (pre, post, loc_t, dmg_t, pids) in enumerate(dl):
                if step >= steps_per_epoch:
                    break
                pre, post = pre.to(device, non_blocking=True), post.to(device, non_blocking=True)
                loc_t, dmg_t = loc_t.to(device, non_blocking=True), dmg_t.to(device, non_blocking=True)
                peril = peril_batch(pids, info, device, a.peril_dropout) if a.film else None
                loss = loss_fn(*model(pre, post, peril), loc_t, dmg_t, class_w, a.dice)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot, n = tot + loss.item(), n + 1
                if step % 200 == 0 and available_ram_gb() < a.min_free_ram_gb:
                    raise RuntimeError("host RAM low, stopping to protect the server")
            rec = {"epoch": ep, "loss": round(tot / max(n, 1), 4), "lr": opt.param_groups[0]["lr"],
                   "train_min": round((time.time() - t0) / 60, 1),
                   "gpu_peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                   "ram_avail_gb": round(available_ram_gb(), 1)}
            if main_proc:  # evaluation and checkpoints on GPU 0 only; the other GPU waits at the barrier
                torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "epoch": ep, "args": vars(a)}, out / "last.pt")
                if (ep + 1) % a.eval_every == 0 or ep == end_ep - 1:
                    r = evaluate(net, val_items, device, a.workers, info=info, seen=seen)
                    rec["val"] = {k: round(v, 4) for k, v in r.items()}
                    if r["score"] > best:
                        best = r["score"]
                        torch.save({"model": net.state_dict(), "epoch": ep, "args": vars(a)}, out / "best.pt")
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if distributed:
                torch.distributed.barrier()

    if distributed:
        torch.distributed.destroy_process_group()
    if not main_proc:
        return
    log.close()
    model = net
    if a.holdout_fold >= 0:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
        rec = holdout_record(model, held_items, device, a.workers, info, seen, a.holdout_fold, len(train_items))
        (out / "fold_metrics.json").write_text(json.dumps(rec, indent=2))
    if a.eval_test and a.holdout_fold < 0:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
        res = {}
        for split in ("test", "hold"):
            res[split] = evaluate(model, list_pairs(split), device, a.workers)
            res[split + "_tta"] = evaluate(model, list_pairs(split), device, a.workers, tta=True)
            print(split, json.dumps({k: round(v, 4) for k, v in res[split].items()}), flush=True)
            print(split + "_tta", json.dumps({k: round(v, 4) for k, v in res[split + "_tta"].items()}), flush=True)
        (out / "test_metrics.json").write_text(json.dumps(res, indent=2))
        import model_card                                  # the card is written from the run's own records (governance: control T2)
        model_card.write(out)


if __name__ == "__main__":
    main()
