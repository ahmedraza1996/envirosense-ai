"""Writes notebooks/strong_baseline_replication.ipynb (a plain, linear notebook). Edit the cells here, then re-run this script.
  python notebooks/build_strong_baseline_notebook.py"""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Strong baseline replication (Hafner, Gerard et al. 2025)

Re-trains the **Strong Baseline** of *DisasterAdaptiveNet* (IJAEOG 143:104756) on the xView2 split, with the authors' own code copied into this notebook
cell by cell: model, loss, augmentation, data sampling, schedule, inference and score. Source: github.com/SebastianHafner/DisasterAdaptiveNet,
commit `fada4e7`, configs `base.yaml` + `strong_baseline_xview2.yaml`. The paper reports **0.739** (localisation F1 0.852, damage F1 0.691) for this model.

Where the paper text and the published code disagree, this notebook follows the code: class weights are equal (0.2 for each of the 5 outputs, not
inverse frequency), the optimiser's weight decay is 0.01 (hard-coded in `train_network.py`; the config's 1e-6 is unused), crops are 512 px with a random
size between 445 and 602 px in 80% of samples (the paper text says 529 to 715 resized to 608).

Changes forced by our server (2 x Tesla P40, 4 CPU cores, 60% GPU memory cap):
- **Batch 16** is reached as 2 accumulation steps of 8, split over 2 GPUs. Each GPU sees 4 images per forward pass, exactly as in the original 4-GPU
  `DataParallel` run, so batch-norm statistics match. Only the Dice term differs slightly (computed per half batch, then averaged).
- 3 data-loading workers instead of 8; masks are written to `runs/strong_baseline_replication/masks/`, not into the dataset folder.

Set `SB_SMOKE=1` in the environment for a two-minute check on a handful of tiles.
""")

code(r"""
import json, math, os, random, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from shapely.wkt import loads as wkt_loads
from sklearn.model_selection import train_test_split

ROOT = Path.home() / 'envirosense'
XBD_DIR = ROOT / 'data' / 'xbd'
OUT = ROOT / 'runs' / 'strong_baseline_replication'
os.environ.setdefault('TORCH_HOME', str(ROOT / '.cache' / 'torch'))
SMOKE = os.environ.get('SB_SMOKE') == '1'
if SMOKE:
    OUT = OUT.with_name(OUT.name + '_smoke')
OUT.mkdir(parents=True, exist_ok=True)

CFG = dict(                      # configs/base.yaml + strong_baseline_xview2.yaml, and the values the code actually uses
    seed=321, lr=2e-4, weight_decay=0.01, batch_size=16, epochs=40, milestones=[5, 11, 17, 23, 29, 33], gamma=0.5,
    crop=512, class_weights=[0.2] * 5, loc_threshold=0.38, tta_all_flips=True, val_fraction=0.1,
    micro_batch=8, val_batch=8, workers=3, gpu_mem_fraction=0.6)
if SMOKE:
    CFG.update(epochs=2, micro_batch=4, val_batch=4, gpu_mem_fraction=0.5, workers=1)   # one GPU carrying the per-GPU load of the full run
ACCUM = CFG['batch_size'] // CFG['micro_batch']

torch.manual_seed(CFG['seed']); np.random.seed(CFG['seed'])      # python `random` is not seeded, as in the original (RANDOM_SEED: False)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
cv2.setNumThreads(0)
GPUS = list(range(torch.cuda.device_count()))[: (1 if SMOKE else 2)]
for g in GPUS:
    torch.cuda.set_per_process_memory_fraction(CFG['gpu_mem_fraction'], g)
device = torch.device(f'cuda:{GPUS[0]}')
print('smoke' if SMOKE else 'full run', '| GPUs', GPUS, '| batch', CFG['batch_size'], '=', ACCUM, 'x', CFG['micro_batch'], '| out', OUT)
""")

md(r"""
## 1. Masks from the label files (`create_masks.py`)
Building mask from the *pre* labels (255 inside polygons); damage mask from the *post* labels: 1 no damage, 2 minor, 3 major, 4 destroyed, and
**un-classified counted as no damage**, as in the original.
""")

code(r"""
DAMAGE = {'no-damage': 1, 'minor-damage': 2, 'major-damage': 3, 'destroyed': 4, 'un-classified': 1}

def polygon_mask(poly, size=(1024, 1024)):
    m = np.zeros(size, np.uint8)
    as_int = lambda c: np.array(c).round().astype(np.int32)
    cv2.fillPoly(m, [as_int(poly.exterior.coords)], 1)
    cv2.fillPoly(m, [as_int(i.coords) for i in poly.interiors], 0)
    return m

def make_masks(job):
    split, name = job                              # name like 'guatemala-volcano_00000000'
    out_loc = OUT / 'masks' / split / f'{name}_pre_disaster.png'
    out_dmg = OUT / 'masks' / split / f'{name}_post_disaster.png'
    if out_loc.exists() and out_dmg.exists():
        return
    pre = json.load(open(XBD_DIR / split / 'labels' / f'{name}_pre_disaster.json'))
    post = json.load(open(XBD_DIR / split / 'labels' / f'{name}_post_disaster.json'))
    loc, dmg = np.zeros((1024, 1024), np.uint8), np.zeros((1024, 1024), np.uint8)
    for f in pre['features']['xy']:
        loc[polygon_mask(wkt_loads(f['wkt'])) > 0] = 255
    for f in post['features']['xy']:
        dmg[polygon_mask(wkt_loads(f['wkt'])) > 0] = DAMAGE[f['properties']['subtype']]
    cv2.imwrite(str(out_loc), loc, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    cv2.imwrite(str(out_dmg), dmg, [cv2.IMWRITE_PNG_COMPRESSION, 9])

def tile_names(split):
    return sorted(p.name[:-len('_pre_disaster.png')] for p in (XBD_DIR / split / 'images').glob('*_pre_disaster.png'))

SPLITS = {s: tile_names(s) for s in ('train', 'tier3', 'test', 'hold')}
if SMOKE:
    SPLITS = {s: v[:: max(1, len(v) // 12)][:12] for s, v in SPLITS.items()}
jobs = [(s, n) for s, names in SPLITS.items() for n in names]
for s in SPLITS:
    (OUT / 'masks' / s).mkdir(parents=True, exist_ok=True)
t0 = time.time()
with Pool(3) as pool:
    pool.map(make_masks, jobs, chunksize=32)
print({s: len(v) for s, v in SPLITS.items()}, f'masks ready in {time.time() - t0:.0f} s')
""")

md(r"""
## 2. Training and validation tiles (`get_samples_legacy`)
train + tier3, sorted by name; 10% held out for validation, stratified by event (`random_state=321`). Every training tile that contains minor, major
or destroyed buildings is listed twice (`OVERSAMPLE_BUILDINGS`).
""")

code(r"""
def has_damage(sample):
    split, name = sample
    d = cv2.imread(str(OUT / 'masks' / split / f'{name}_post_disaster.png'), cv2.IMREAD_UNCHANGED)
    return bool(((d >= 2) & (d <= 4)).any())

pool_samples = sorted([('train', n) for n in SPLITS['train']] + [('tier3', n) for n in SPLITS['tier3']], key=lambda s: s[1])
events = [n.rsplit('_', 1)[0] for _, n in pool_samples]
train_idx, val_idx = train_test_split(np.arange(len(pool_samples)), test_size=CFG['val_fraction'], random_state=CFG['seed'],
                                      stratify=None if SMOKE else events)
with Pool(3) as pool:
    damaged = pool.map(has_damage, [pool_samples[i] for i in train_idx], chunksize=64)
train_samples = [pool_samples[i] for i in train_idx] + [pool_samples[i] for i, d in zip(train_idx, damaged) if d]
val_samples = [pool_samples[i] for i in val_idx]
print(f'train {len(train_samples)} (of which {sum(damaged)} damaged tiles listed twice) | val {len(val_samples)}')
""")

md(r"""
## 3. Augmentation (`utils/augmentations.py`, unchanged)
Vertical flip (p 0.5), quarter turn (p 0.95), small rotation and scale about a random point (p 0.4), and the **smart crop**: of 1 to 10 random crops, keep
the one with the most damaged pixels, weighted by class rarity. Images are scaled to [-1, 1] (BGR order, as read by OpenCV), damage becomes 4 one-hot channels.
""")

code(r"""
class RandomFlip:
    def __init__(self, p): self.p = 1 - p
    def __call__(self, args):
        img, msk = args
        if random.random() > self.p:
            img, msk = np.flip(img, axis=0), np.flip(msk, axis=0)
        return img.copy(), msk.copy()

class RandomRotate:
    def __init__(self, p): self.p = 1 - p
    def __call__(self, args):
        img, msk = args
        if random.random() > self.p:
            rot = random.randrange(4)
            if rot > 0:
                img, msk = np.rot90(img, k=rot).copy(), np.rot90(msk, k=rot).copy()
        return img, msk

class RandomAffine:
    def __init__(self, p): self.p = 1 - p
    def __call__(self, args):
        img, msk = args
        if random.random() > self.p:
            pnt = (img.shape[0] // 2 + random.randint(-320, 320), img.shape[1] // 2 + random.randint(-320, 320))
            scale, angle = 0.9 + random.random() * 0.2, random.randint(0, 20) - 10
            if angle != 0 or scale != 1:
                m = cv2.getRotationMatrix2D(pnt, angle, scale)
                img = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                msk = cv2.warpAffine(msk, m, (msk.shape[1], msk.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return img, msk

class RandomSmartCrop:
    weights = [1.0, 9.047880324809197, 8.682076906271057, 12.963227101725556]       # the 'legacy' weights used for the xView2 split
    def __init__(self, p, size): self.p, self.size = 1 - p, size
    def __call__(self, args):
        img, msk = args
        crop = self.size
        if random.random() > self.p:
            crop = random.randint(int(self.size / 1.15), int(self.size / 0.85))
        bx, by, best = random.randint(0, img.shape[1] - crop), random.randint(0, img.shape[0] - crop), -1
        for _ in range(random.randint(1, 10)):
            x0, y0 = random.randint(0, img.shape[1] - crop), random.randint(0, img.shape[0] - crop)
            sc = sum((msk[y0:y0 + crop, x0:x0 + crop, 1] == c + 1).sum() * self.weights[c] for c in range(4))
            if sc > best:
                best, bx, by = sc, x0, y0
        img, msk = img[by:by + crop, bx:bx + crop, :], msk[by:by + crop, bx:bx + crop]
        if crop != self.size:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            msk = cv2.resize(msk, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        return img, msk

def normalise(args):
    img, msk = args
    return np.asarray(img, dtype='float32') / 127 - 1, msk

def one_hot_damage(args):
    img, msk = args
    hot = np.zeros(msk.shape[:2] + (4,), np.float32)
    for i in range(4):
        hot[msk[:, :, 1] == i + 1, i] = 1
    return img, np.concatenate([msk[:, :, :1], hot], axis=-1)

def compose(fs):
    def run(args):
        for f in fs:
            args = f(args)
        return args
    return run

TRAIN_AUG = compose([RandomFlip(0.5), RandomRotate(0.95), RandomAffine(0.4), RandomSmartCrop(0.8, CFG['crop']), normalise, one_hot_damage])
EVAL_AUG = compose([normalise, one_hot_damage])

class XBD(torch.utils.data.Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, i):
        split, name = self.samples[i]
        pre = cv2.imread(str(XBD_DIR / split / 'images' / f'{name}_pre_disaster.png'), cv2.IMREAD_COLOR)
        post = cv2.imread(str(XBD_DIR / split / 'images' / f'{name}_post_disaster.png'), cv2.IMREAD_COLOR)
        loc = cv2.imread(str(OUT / 'masks' / split / f'{name}_pre_disaster.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
        dmg = cv2.imread(str(OUT / 'masks' / split / f'{name}_post_disaster.png'), cv2.IMREAD_UNCHANGED)
        img, msk = self.transform((np.concatenate([pre, post], axis=2), np.stack((loc, dmg), axis=-1)))
        return torch.from_numpy(img.transpose(2, 0, 1)).float(), torch.from_numpy(msk.transpose(2, 0, 1)).bool()

x, y = XBD(train_samples, TRAIN_AUG)[0]
print('one training sample:', tuple(x.shape), tuple(y.shape), 'value range', round(float(x.min()), 2), round(float(x.max()), 2))
""")

md(r"""
## 4. Model (`utils/models.py`, `StrongBaselineNet`)
One U-Net with an ImageNet ResNet-34 encoder and a light decoder (48 to 320 channels) is applied to the before and to the after image; the two 48-channel
outputs are concatenated and a 1x1 convolution gives 5 maps: building, and one map per damage class (each its own yes/no output).
""")

code(r"""
class ConvRelu(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True))

class StrongBaselineNet(nn.Module):
    def __init__(self):
        super().__init__()
        enc, dec = [64, 64, 128, 256, 512], [48, 64, 96, 160, 320]
        self.conv6, self.conv6_2 = ConvRelu(enc[4], dec[4]), ConvRelu(dec[4] + enc[3], dec[4])
        self.conv7, self.conv7_2 = ConvRelu(dec[4], dec[3]), ConvRelu(dec[3] + enc[2], dec[3])
        self.conv8, self.conv8_2 = ConvRelu(dec[3], dec[2]), ConvRelu(dec[2] + enc[1], dec[2])
        self.conv9, self.conv9_2 = ConvRelu(dec[2], dec[1]), ConvRelu(dec[1] + enc[0], dec[1])
        self.conv10 = ConvRelu(dec[1], dec[0])
        self.res = nn.Conv2d(dec[0] * 2, 5, 1)
        for m in self.modules():                       # decoder initialisation; the encoder below keeps its ImageNet weights
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        self.conv1, self.conv2 = nn.Sequential(r.conv1, r.bn1, r.relu), nn.Sequential(r.maxpool, r.layer1)
        self.conv3, self.conv4, self.conv5 = r.layer2, r.layer3, r.layer4

    def forward_once(self, x):
        e1 = self.conv1(x); e2 = self.conv2(e1); e3 = self.conv3(e2); e4 = self.conv4(e3); e5 = self.conv5(e4)
        up = lambda t: F.interpolate(t, scale_factor=2)
        d = self.conv6_2(torch.cat([self.conv6(up(e5)), e4], 1))
        d = self.conv7_2(torch.cat([self.conv7(up(d)), e3], 1))
        d = self.conv8_2(torch.cat([self.conv8(up(d)), e2], 1))
        d = self.conv9_2(torch.cat([self.conv9(up(d)), e1], 1))
        return self.conv10(up(d))

    def forward(self, x):                               # x: before (channels 0-2) and after (3-5) stacked
        return self.res(torch.cat([self.forward_once(x[:, :3]), self.forward_once(x[:, 3:])], 1))

net = StrongBaselineNet()
print(f'parameters: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M (paper: 25.7 M)')
model = nn.DataParallel(net, device_ids=GPUS).to(device)
""")

md(r"""
## 5. Loss (`ComboLoss`: focal + Dice on each of the 5 outputs, weight 0.2 each)
""")

code(r"""
EPS = 1e-6

def focal(p, t, gamma=2):
    p, t = p.contiguous().view(-1).clamp(EPS, 1 - EPS), t.contiguous().view(-1).float().clamp(EPS, 1 - EPS)
    pt = (1 - t) * (1 - p) + t * p
    return (-(1 - pt) ** gamma * torch.log(pt)).mean()

def dice(p, t):
    p, t = p.contiguous().view(1, -1), t.contiguous().view(1, -1).float()
    inter = (p * t).sum(1)
    return (1 - (2 * inter + EPS) / (p.sum(1) + t.sum(1) + EPS)).mean()

def combo_loss(logits, msk):
    loss = 0
    for c in range(5):
        p = torch.sigmoid(logits[:, c])
        loss = loss + (focal(p, msk[:, c]) + dice(p, msk[:, c])) * CFG['class_weights'][c]
    return loss
""")

md(r"""
## 6. Training
AdamW (lr 2e-4, weight decay 0.01), learning rate halved after epochs 5, 11, 17, 23, 29 and 33, 40 epochs. After every epoch the loss is computed
on the full-size validation tiles and the checkpoint with the lowest validation loss is kept (as in `train_network.py`). The last epoch is also saved,
so the cell continues from where it stopped if the server restarts.
""")

code(r"""
opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=CFG['milestones'], gamma=CFG['gamma'])
loader = torch.utils.data.DataLoader(XBD(train_samples, TRAIN_AUG), batch_size=CFG['micro_batch'], shuffle=True, drop_last=True,
                                     num_workers=CFG['workers'], pin_memory=True, persistent_workers=True)
val_loader = torch.utils.data.DataLoader(XBD(val_samples, EVAL_AUG), batch_size=CFG['val_batch'], num_workers=CFG['workers'])

start, best = 1, float('inf')
if (OUT / 'last.pt').exists():
    ck = torch.load(OUT / 'last.pt', map_location=device, weights_only=False)
    net.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    start, best = ck['epoch'] + 1, ck['best']
    print('continuing after epoch', ck['epoch'])

@torch.no_grad()
def val_loss():
    model.eval()
    vals = [combo_loss(model(x.to(device)), y.to(device)).item() for x, y in val_loader]
    model.train()
    return float(np.mean(vals))

log = open(OUT / 'train_log.csv', 'a')
for epoch in range(start, CFG['epochs'] + 1):
    model.train(); t0, losses = time.time(), []
    opt.zero_grad()
    for step, (x, y) in enumerate(loader, 1):
        loss = combo_loss(model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True)) / ACCUM
        loss.backward(); losses.append(loss.item() * ACCUM)
        if step % ACCUM == 0:
            opt.step(); opt.zero_grad()
    lr = opt.param_groups[0]['lr']
    sched.step()
    v = val_loss()
    if v < best:
        best = v
        torch.save({'model': net.state_dict(), 'epoch': epoch, 'cfg': CFG}, OUT / 'best.pt')
    torch.save({'model': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': epoch, 'best': best}, OUT / 'last.pt')
    line = f'{epoch},{lr:.2e},{np.mean(losses):.4f},{v:.4f},{(time.time() - t0) / 60:.1f}'
    log.write(line + '\n'); log.flush()
    print(f'epoch {epoch:2d} | lr {lr:.1e} | train {np.mean(losses):.4f} | val {v:.4f}{" (best)" if v == best else ""} | {(time.time() - t0) / 60:.1f} min')
log.close()
""")

md(r"""
## 7. Prediction and xView2 score (`create_submission.py`, `compute_metrics.py`)
Average of the 4 flips; a pixel is a building where that output is above 0.38; its damage is the largest of the 4 damage outputs. The score uses the
official xBD target images: localisation F1 over all pixels, damage F1 per class only on target building pixels (and only where a building is
predicted), harmonic mean of the 4 damage F1 values, score = 0.3 x localisation + 0.7 x damage.
""")

code(r"""
net.load_state_dict(torch.load(OUT / 'best.pt', map_location=device, weights_only=False)['model'])
model.eval()

def counts(pred, targ, c):
    return np.array([((pred == c) & (targ == c)).sum(), ((pred != c) & (targ == c)).sum(), ((pred == c) & (targ != c)).sum()])   # TP, FN, FP

def f1(tp, fn, fp):
    if tp == 0:
        return 0.0
    p, r = tp / (tp + fp), tp / (tp + fn)
    return 2 * p * r / (p + r)

@torch.no_grad()
def score_split(split):
    loc_c, dmg_c = np.zeros(3, np.int64), np.zeros((4, 3), np.int64)
    for name in SPLITS[split]:
        x, _ = XBD([(split, name)], EVAL_AUG)[0]
        x = x.to(device)
        batch = torch.stack([x, x.flip(1), x.flip(2), x.flip(1).flip(2)] if CFG['tta_all_flips'] else [x])
        y = torch.sigmoid(model(batch)).cpu()
        preds = [y[0]] + ([y[1].flip(1), y[2].flip(2), y[3].flip(1).flip(2)] if CFG['tta_all_flips'] else [])
        p = torch.stack(preds).mean(0).numpy()
        loc = (p[0] > CFG['loc_threshold']).astype(np.uint8)
        dmg = (p[1:].argmax(0) + 1).astype(np.uint8) * loc
        lt = (cv2.imread(str(XBD_DIR / split / 'targets' / f'{name}_pre_disaster_target.png'), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8)
        dt = cv2.imread(str(XBD_DIR / split / 'targets' / f'{name}_post_disaster_target.png'), cv2.IMREAD_UNCHANGED)
        loc_c += counts(loc, lt, 1)
        on = dt > 0
        for c in range(1, 5):
            dmg_c[c - 1] += counts(dmg[on], dt[on], c)
    lf1 = f1(*loc_c)
    f1s = [f1(*r) for r in dmg_c]
    df1 = 4 / sum((v + 1e-6) ** -1 for v in f1s)
    return dict(score=0.3 * lf1 + 0.7 * df1, loc_f1=lf1, dmg_f1=df1, no_damage=f1s[0], minor=f1s[1], major=f1s[2], destroyed=f1s[3])

results = {s: score_split(s) for s in ('test', 'hold')}
json.dump(results, open(OUT / 'results.json', 'w'), indent=2)
for s, r in results.items():
    print(s, ' | '.join(f'{k} {v:.3f}' for k, v in r.items()))
""")

md(r"""
## 8. Comparison
""")

code(r"""
rows = [('Paper, strong baseline (xView2 split, mean of 3 runs)', 0.739, 0.852, 0.691),
        ('Ours before this notebook, best run (E16, test)', 0.622, 0.794, None),
        ('This replication, test', results['test']['score'], results['test']['loc_f1'], results['test']['dmg_f1']),
        ('This replication, hold', results['hold']['score'], results['hold']['loc_f1'], results['hold']['dmg_f1'])]
print(f'{"":58s} score  loc F1  damage F1')
for name, s, l, d in rows:
    print(f'{name:58s} {s:.3f}  {l:.3f}   {"" if d is None else f"{d:.3f}"}')
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    c["source"] = c["source"].splitlines(keepends=True)
out = Path(__file__).with_name("strong_baseline_replication.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
