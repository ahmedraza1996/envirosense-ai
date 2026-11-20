"""Writes notebooks/ablation_study.ipynb: every full-image model we trained, scored the same way, side by side. Edit the cells here, then re-run this script.
  python notebooks/build_ablation_notebook.py
Run on the server (reads runs/ and data/xbd/):  .venv/bin/jupyter nbconvert --to notebook --execute notebooks/ablation_study.ipynb --output-dir runs/ablation
ABL_SMOKE=1 scores 12 hold tiles only (two-minute check); ABL_GPU picks the GPU (default 1)."""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# Ablation study: from the first model to the best one

Every full-image damage model we trained, scored **the same way on the same images**, so the effect of each change is visible.

- **Task:** for every pixel of a 1024 × 1024 after-disaster satellite tile, say whether it is a building and, if so, how damaged it is
  (no damage, minor, major, destroyed).
- **Score:** the official xView2 score = 0.3 × building F1 + 0.7 × damage F1 (harmonic mean of the four class F1 values). It is between 0 and 1; higher is better.
- **Images:** xBD *test* (933 tile pairs) and *hold* (933 pairs). Neither was used for training or for picking checkpoints. Both contain the same disasters as training,
  so they measure in-distribution quality. Results on disasters never seen in training are a separate experiment (E19).
- **Caveat:** each model was trained once (one seed). Differences under about 0.01 may be noise.

Sections:
1. The models and what changed at each step
2. Scores (test and hold), per class
3. Robustness to badly aligned before/after images
4. Calibration (does 70% confidence mean 70% correct?)
5. Fresh scoring on the hold set: per hazard, per disaster, confusion matrix
6. Pictures: the same tiles through every model; best and worst tiles of the best model
7. Other approaches we tried (not the same task)
8. Conclusion
""")

code(r"""
import json, os, sys, time
from pathlib import Path

ROOT = Path.home() / 'envirosense'
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('TORCH_HOME', str(ROOT / '.cache' / 'torch'))
os.environ.setdefault('TORCH_DISABLE_NATIVE_JIT', '1')

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from IPython.display import Markdown, display

import seg_benchmark as sb

RUNS = ROOT / 'runs'
OUT = RUNS / 'ablation'
OUT.mkdir(parents=True, exist_ok=True)
SMOKE = os.environ.get('ABL_SMOKE') == '1'
GPU = int(os.environ.get('ABL_GPU', '1'))
device = torch.device(f'cuda:{GPU}' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    torch.cuda.set_per_process_memory_fraction(0.25, GPU)   # training may be using the same GPU
torch.set_num_threads(2)
cv2.setNumThreads(1)
pd.set_option('display.precision', 3)
CLASSES = sb.DMG_NAMES
COLOURS = np.array([[0, 0, 0], [80, 200, 80], [250, 220, 60], [250, 140, 30], [220, 30, 30]], np.uint8)   # none, no damage, minor, major, destroyed
print('device', device, '| smoke' if SMOKE else '| full run')
""")

md(r"""
## 1. The models and what changed at each step

Each row changes one thing compared with the row it builds on (column *from*), so the score difference shows what that change did.
All use the same U-Net with an ImageNet ResNet-34 encoder (24 M parameters), random 512 px training crops of xBD train + tier3 (8,252 pairs) and the same 916
pairs for picking the checkpoint. **R** is the published *strong baseline* of Hafner, Gerard et al. (2025), re-trained here with the authors' recipe.
""")

code(r"""
MODELS = pd.DataFrame([
    # id, run folder, short name, built on, what changed, experiment
    ('M1', 'S_r34_post_const', 'After image only (constant lr)', '-', 'after image only; constant learning rate; Dice loss only on classes present', 'E11'),
    ('M2', 'S_r34_post', 'After image only', 'M1', 'learning rate decays (cosine); Dice loss on all classes', 'E09'),
    ('M3', 'S_r34_early', 'Before + after stacked', 'M2', 'before and after image stacked as 6 input channels (early fusion)', 'E12'),
    ('M4', 'S_r34_paired', 'Siamese (before | after)', 'M3', 'the same U-Net reads each image; features joined at the end (late fusion)', 'E13'),
    ('M5', 'S_r34_paired_ext', '+ 40 epochs', 'M4', '40 more epochs (80 in total)', 'E14'),
    ('M6', 'S_r34_paired_ctl', '+ 30 epochs (control)', 'M5', '30 more epochs, nothing else changed', 'E16'),
    ('M7', 'S_r34_paired_wgt', '+ minor-class weight', 'M5', '30 more epochs, minor-damage loss weight x1.5', 'E16'),
    ('M8', 'S_r34_paired_aug', '+ misalignment augmentation', 'M5', '30 more epochs, before image randomly shifted / rotated / zoomed in 60% of pairs', 'E16'),
    ('M9', 'S_r34_paired_mis', '+ misalignment + minor weight', 'M5', 'both changes of M7 and M8 (approved default in the app)', 'E15'),
    ('M10', 'S_r34_paired_rob', '+ strong augmentation', 'M8', 'also any-angle rotation, zoom, perspective, colour changes', 'E18'),
    ('M11', 'S_r34_paired_augcol', '+ mild colour augmentation', 'M8', 'also independent colour changes of the two dates, half strength', 'E18b'),
    ('R', 'strong_baseline_replication', 'Strong baseline (replication)', '-', 'published recipe: lighter decoder, focal + Dice loss, smart crops, damaged-tile oversampling, 4-flip test-time averaging', 'R1'),
], columns=['id', 'run', 'name', 'from', 'change', 'exp']).set_index('id')
MODELS['available'] = [(RUNS / r / 'best.pt').exists() for r in MODELS.run]
MODELS
""")

md(r"""
## 2. Scores
Stored scores from the evaluation run after each training (the same scorer as the official xView2 code). *TTA* = averaged with a left-right flipped copy.
""")

code(r"""
def stored(run):
    if run == 'strong_baseline_replication':
        f = RUNS / run / 'results.json'
        if not f.exists():
            return {}
        r = json.loads(f.read_text())          # the replication scores with 4-flip averaging, as the authors do
        rename = {'no_damage': 'no-damage', 'minor': 'minor-damage', 'major': 'major-damage'}
        return {s: {rename.get(k, k): v for k, v in m.items()} for s, m in r.items()}
    f = RUNS / run / 'test_metrics.json'
    return json.loads(f.read_text()) if f.exists() else {}

rows = []
for mid, m in MODELS.iterrows():
    s = stored(m.run)
    if not s:
        continue
    t, h = s.get('test', {}), s.get('hold', {})
    rows.append(dict(id=mid, name=m['name'], test=t.get('score'), hold=h.get('score'), test_tta=s.get('test_tta', {}).get('score'),
                     building_f1=t.get('loc_f1'), damage_f1=t.get('dmg_f1'), **{c.split('-')[0]: t.get(c) for c in CLASSES}))
SCORES = pd.DataFrame(rows).set_index('id')
display(Markdown('**Test split; per-class F1 on test.** Highest value of each column in bold.'))
SCORES.style.format(precision=3, na_rep='-').highlight_max(subset=SCORES.columns[1:], props='font-weight:bold')
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 4.2))
x = np.arange(len(SCORES))
ax.bar(x - 0.2, SCORES.test, 0.4, label='test', color='#3b6fb6')
ax.bar(x + 0.2, SCORES.hold, 0.4, label='hold', color='#9bb8e0')
for ref, label in [(0.739, 'published strong baseline 0.739'), (0.814, 'MambaBDA-Base, reported 0.814 (own protocol)')]:
    ax.axhline(ref, ls='--', lw=1, color='#888')
    ax.text(len(SCORES) - 0.5, ref + 0.006, label, ha='right', fontsize=8, color='#555')
ax.set_xticks(x, [f'{i}\n{n}' for i, n in zip(SCORES.index, SCORES.name)], fontsize=7, rotation=0)
ax.set_ylabel('xView2 score'); ax.set_ylim(0, 0.9); ax.legend(loc='upper left', frameon=False)
ax.set_title('Score of every training iteration (one run each)')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(OUT / 'scores.png', dpi=150); plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 3.8))
short = [c.split('-')[0] for c in CLASSES] + ['building_f1']
w = 0.8 / len(short)
for k, c in enumerate(short):
    ax.bar(np.arange(len(SCORES)) + (k - len(short) / 2 + 0.5) * w, SCORES[c], w, label=c.replace('_f1', ''))
ax.set_xticks(np.arange(len(SCORES)), SCORES.index); ax.set_ylabel('F1 on test'); ax.set_ylim(0, 1)
ax.legend(ncol=5, frameon=False, fontsize=8, loc='upper left'); ax.set_title('Per-class F1: minor damage is the weakest class for every model')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(OUT / 'per_class.png', dpi=150); plt.show()
""")

md(r"""
**What each step did** (test score, change against the row it builds on):
""")

code(r"""
lines = []
for mid, m in MODELS.iterrows():
    if mid not in SCORES.index or m['from'] not in SCORES.index:
        continue
    d = SCORES.test[mid] - SCORES.test[m['from']]
    lines.append(f"- **{mid} {m['name']}** vs {m['from']}: {d:+.3f} ({m.change})")
display(Markdown('\n'.join(lines)))
""")

md(r"""
## 3. Robustness: what happens when the before and after image do not line up
Real before and after images are never perfectly aligned. On 156 hold tiles the before image was shifted, rotated, zoomed or recoloured on purpose, and the
score re-computed against the unchanged labels (`src/robustness.py`). A flat line means the model keeps working with imperfect inputs.
""")

code(r"""
rob = {}
for mid, m in MODELS.iterrows():
    f = RUNS / m.run / 'robustness.json'
    if f.exists():
        rob[mid] = {r['condition']: r['score'] for r in json.loads(f.read_text())['results']}
ROB = pd.DataFrame(rob)
pick = [c for c in ROB.index if c.startswith(('as stored', 'shift', 'rotation', 'zoom')) and 'corrected' not in c and 'register' not in c]
display(ROB.loc[[c for c in ROB.index if 'corrected' not in c]].style.format(precision=3, na_rep='-').highlight_max(axis=1, props='font-weight:bold'))

fig, ax = plt.subplots(figsize=(11, 3.8))
for mid in ROB.columns:
    ax.plot(range(len(pick)), ROB.loc[pick, mid], marker='o', ms=4, lw=2 if mid in ('M8', 'M9') else 1, label=f'{mid} {MODELS.name[mid]}')
ax.set_xticks(range(len(pick)), [p.replace(' (', '\n(') for p in pick], fontsize=7); ax.set_ylabel('xView2 score (156 hold tiles)')
ax.legend(fontsize=7, frameon=False, ncol=2); ax.set_title('Misalignment augmentation (M8, M9) keeps the score when images do not line up')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(OUT / 'robustness.png', dpi=150); plt.show()
""")

md(r"""
## 4. Calibration: can the confidence be trusted?
On 200 validation pairs: *ECE* is the average gap between the confidence the model gives and how often it is right (0 = perfect).
The app marks structures under 70% confidence for review; the table shows how many pixels stay above each threshold and how many of those are wrong.
""")

code(r"""
for mid, m in MODELS.iterrows():
    f = RUNS / m.run / 'calibration.json'
    if not f.exists():
        continue
    c = json.loads(f.read_text())
    display(Markdown(f"**{mid} {m['name']}**: ECE {c['ece_before']:.3f}, pixel accuracy {c['accuracy_pixels']:.3f}, mean confidence {c['mean_confidence_before']:.3f}"))
    display(pd.DataFrame(c['coverage_risk_after']).set_index('threshold').T.style.format(precision=3))
""")

md(r"""
## 5. Fresh scoring on the hold set
Each available model is run again on the hold tiles here, tile by tile, so the score can be split **by hazard type and by disaster**, and a confusion matrix
can be drawn. The overall number must match the stored hold score of section 2 (a check that this notebook scores the same way). Tile counts are cached in
`runs/ablation/`, so a re-run only scores what is new.
""")

code(r"""
INFO = sb.pair_info()                                    # pair_id -> (disaster, hazard index, fold, official split)
HOLD = sb.list_pairs('hold')
if SMOKE:
    HOLD = HOLD[::78][:12]

def load_model(run):
    ck = torch.load(RUNS / run / 'best.pt', map_location='cpu', weights_only=False)
    if run == 'strong_baseline_replication':
        import torchvision                                # same network as notebooks/strong_baseline_replication.ipynb (section 4)
        src = json.loads((ROOT / 'notebooks' / 'strong_baseline_replication.ipynb').read_text())
        cell = next(''.join(c['source']) for c in src['cells'] if 'class StrongBaselineNet' in ''.join(c['source']))
        g = {'nn': torch.nn, 'F': F, 'torch': torch, 'torchvision': torchvision}   # one namespace, so the classes see each other
        exec(cell.split('net = StrongBaselineNet()')[0], g)
        net = g['StrongBaselineNet']()
        net.load_state_dict(ck['model'])
        return net.to(device).eval(), 'sb', ck.get('epoch')
    a = ck['args']
    net = sb.SiameseUNet(a['encoder'], mode=a['mode'], film=a.get('film', False), pretrained=False)
    net.load_state_dict(ck['model'])
    return net.to(device).eval(), 'ours', ck.get('epoch')

def read(split, pid):
    im = lambda n, f=cv2.IMREAD_COLOR: cv2.imread(str(sb.XBD / split / n), f)
    return (im(f'images/{pid}_pre_disaster.png'), im(f'images/{pid}_post_disaster.png'),
            im(f'targets/{pid}_pre_disaster_target.png', cv2.IMREAD_UNCHANGED), im(f'targets/{pid}_post_disaster_target.png', cv2.IMREAD_UNCHANGED))

@torch.no_grad()
def predict(net, kind, pre_bgr, post_bgr):
    # Returns (building mask 0/1, damage class 1..4) for one tile, each model with its own published inference.
    if kind == 'sb':                                      # BGR / 127 - 1, 6 channels, mean of 4 flips, building threshold 0.38
        x = torch.from_numpy((np.concatenate([pre_bgr, post_bgr], 2).astype(np.float32) / 127 - 1).transpose(2, 0, 1)).to(device)
        b = torch.stack([x, x.flip(1), x.flip(2), x.flip(1).flip(2)])
        y = torch.sigmoid(net(b))
        p = torch.stack([y[0], y[1].flip(1), y[2].flip(2), y[3].flip(1).flip(2)]).mean(0)
        loc = (p[0] > 0.38).cpu().numpy()
        dmg = (p[1:].argmax(0) + 1).cpu().numpy()
    else:                                                 # RGB, ImageNet normalisation, threshold 0.5, no averaging (as the stored scores)
        norm = lambda a: torch.from_numpy(((a[:, :, ::-1].astype(np.float32) - sb.MEAN) / sb.STD).transpose(2, 0, 1).copy())[None].to(device)
        l, d = net(norm(pre_bgr), norm(post_bgr))
        loc = (torch.sigmoid(l[0]) > 0.5).cpu().numpy()
        dmg = (d[0].argmax(0) + 1).cpu().numpy()
    return loc.astype(np.uint8), dmg.astype(np.uint8)

def tile_counts(loc, dmg, lt, dt):
    s = sb.XView2Score(); s.add(loc, dmg, lt, dt)
    on = dt > 0                                           # confusion on target building pixels: true class 1..4 x predicted 0 (missed) .. 4
    conf = np.zeros((4, 5), np.int64)
    np.add.at(conf, (dt[on].astype(int) - 1, (dmg * (loc > 0))[on].astype(int)), 1)
    return {**s.counts(), 'conf': conf.tolist()}

def score_hold(mid, run):
    cache = OUT / f"{run}_hold{'_smoke' if SMOKE else ''}.json"
    have = json.loads(cache.read_text()) if cache.exists() else {}
    stamp = (RUNS / run / 'best.pt').stat().st_mtime
    if have.get('stamp') != stamp:                        # checkpoint changed (e.g. a training still running): start again
        have = {'stamp': stamp, 'tiles': {}}
    todo = [it for it in HOLD if it[1] not in have['tiles']]
    if todo:
        net, kind, ep = load_model(run)
        have['epoch'] = ep
        t0 = time.time()
        for k, (split, pid) in enumerate(todo, 1):
            pre, post, lt, dt = read(split, pid)
            have['tiles'][pid] = tile_counts(*predict(net, kind, pre, post), lt, dt)
            if k % 200 == 0:
                cache.write_text(json.dumps(have))
                print(f'  {mid}: {k}/{len(todo)} tiles, {(time.time() - t0) / k:.2f} s per tile', flush=True)
        cache.write_text(json.dumps(have))
        del net; torch.cuda.empty_cache()
    return have

FRESH = {}
for mid, m in MODELS[MODELS.available].iterrows():
    t0 = time.time()
    FRESH[mid] = score_hold(mid, m.run)
    print(f'{mid} {m["name"]}: {len(FRESH[mid]["tiles"])} tiles, {time.time() - t0:.0f} s', flush=True)
""")

code(r"""
def pooled(tiles, pids=None):
    s = sb.XView2Score()
    for pid, c in tiles.items():
        if pids is None or pid in pids:
            s.merge(sb.XView2Score.from_counts(c))
    return s.result()

check = pd.DataFrame.from_dict({mid: {'fresh hold score': pooled(f['tiles'])['score'],
                                      'stored hold score': stored(MODELS.run[mid]).get('hold', {}).get('score', np.nan),
                                      'checkpoint epoch': f.get('epoch')} for mid, f in FRESH.items()}, orient='index')
display(Markdown('**Check:** the fresh score equals the stored one (R is still training when its checkpoint is newer than its stored result).'))
check
""")

code(r"""
HAZ = {p: sb.PERILS[v[1]] for p, v in INFO.items()}
EVT = {p: v[0] for p, v in INFO.items()}
by_haz = pd.DataFrame({mid: {h: pooled(f['tiles'], {p for p in f['tiles'] if HAZ.get(p) == h})['score']
                             for h in sorted({HAZ[p] for p in f['tiles'] if p in HAZ})} for mid, f in FRESH.items()})
n_haz = pd.Series({h: sum(HAZ.get(p) == h for _, p in HOLD) for h in by_haz.index}, name='tiles')
display(Markdown('**xView2 score on hold, by hazard type** (best per row in bold)'))
display(pd.concat([n_haz, by_haz], axis=1).style.format(precision=3, na_rep='-').highlight_max(axis=1, subset=by_haz.columns, props='font-weight:bold'))

by_evt = pd.DataFrame({mid: {e: pooled(f['tiles'], {p for p in f['tiles'] if EVT.get(p) == e})['score']
                             for e in sorted({EVT[p] for p in f['tiles'] if p in EVT})} for mid, f in FRESH.items()})
display(Markdown('**By disaster**'))
by_evt.style.format(precision=3, na_rep='-').background_gradient(cmap='RdYlGn', vmin=0.2, vmax=0.85, axis=None)
""")

code(r"""
best = check['fresh hold score'].drop('R', errors='ignore').idxmax()
show = [m for m in ('M2', 'M4', best, 'R') if m in FRESH]
fig, axes = plt.subplots(1, len(show), figsize=(3.6 * len(show), 3.4))
for ax, mid in zip(np.atleast_1d(axes), show):
    conf = sum(np.array(c['conf']) for c in FRESH[mid]['tiles'].values())
    rate = conf / conf.sum(1, keepdims=True)
    ax.imshow(rate, cmap='Blues', vmin=0, vmax=1)
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f'{rate[i, j]:.2f}', ha='center', va='center', fontsize=7, color='white' if rate[i, j] > 0.5 else 'black')
    ax.set_xticks(range(5), ['missed', 'no', 'minor', 'major', 'destr.'], fontsize=7); ax.set_yticks(range(4), ['no', 'minor', 'major', 'destr.'], fontsize=7)
    ax.set_title(f'{mid} {MODELS.name[mid]}', fontsize=8); ax.set_xlabel('predicted', fontsize=7)
np.atleast_1d(axes)[0].set_ylabel('true class (building pixels)', fontsize=7)
plt.suptitle('Where the damage pixels go (each row sums to 1)', fontsize=9)
plt.tight_layout(); plt.savefig(OUT / 'confusion.png', dpi=150); plt.show()
""")

md(r"""
## 6. Pictures
**6a.** One hold tile per hazard type (the tile with the most damaged buildings), through every model. Colours: green no damage, yellow minor, orange major,
red destroyed; black is "no building".

**6b.** The best and worst tiles of the best model (only tiles with a real amount of damage, so a tile with two buildings cannot top the list).
""")

code(r"""
def paint(loc, dmg):
    return COLOURS[np.where(loc > 0, dmg, 0)]

def damaged_px(pid):
    c = FRESH[best]['tiles'][pid]['conf']
    return sum(sum(r) for r in c[1:])                      # true minor, major, destroyed pixels

tiles = {}
for _, pid in HOLD:
    h = HAZ.get(pid)
    if pid in FRESH[best]['tiles'] and (h not in tiles or damaged_px(pid) > damaged_px(tiles[h])):
        tiles[h] = pid
EXAMPLES = list(tiles.values())

def tile_score(c):
    return sb.XView2Score.from_counts(c).result()['score']

ranked = sorted((p for p in FRESH[best]['tiles'] if damaged_px(p) > 5000), key=lambda p: tile_score(FRESH[best]['tiles'][p]))
WORST, BEST = ranked[:3], ranked[-3:][::-1]

PRED = {}                                                 # (model, tile) -> painted prediction
for mid, m in MODELS[MODELS.available].iterrows():
    net, kind, _ = load_model(m.run)
    for pid in set(EXAMPLES + WORST + BEST):
        pre, post, _, _ = read('hold', pid)
        PRED[mid, pid] = paint(*predict(net, kind, pre, post))
    del net; torch.cuda.empty_cache()

def strip(pids, models, title, fname):
    if not pids:
        return print('no tiles for', title)
    cols = 3 + len(models)
    fig, axes = plt.subplots(len(pids), cols, figsize=(1.9 * cols, 2.0 * len(pids)), squeeze=False)
    for r, pid in enumerate(pids):
        pre, post, lt, dt = read('hold', pid)
        panels = [('before', pre[:, :, ::-1]), ('after', post[:, :, ::-1]), ('truth', paint(lt, dt))]
        panels += [(f'{m}  {tile_score(FRESH[m]["tiles"][pid]):.2f}', PRED[m, pid]) for m in models]
        for c, (name, img) in enumerate(panels):
            ax = axes[r, c]; ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
            if r == 0 or c >= 3:
                ax.set_title(name, fontsize=7)
        axes[r, 0].set_ylabel(f'{HAZ.get(pid)}\n{pid}', fontsize=6)
    plt.suptitle(title, fontsize=9); plt.tight_layout(); plt.savefig(OUT / fname, dpi=110); plt.show()

strip(EXAMPLES, list(FRESH), '6a. Same tiles, every model (number = score on that tile)', 'examples_by_hazard.png')
""")

code(r"""
strip(BEST, [m for m in ('M4', best, 'R') if m in FRESH], f'6b. Best tiles of {best}', 'best_tiles.png')
strip(WORST, [m for m in ('M4', best, 'R') if m in FRESH], f'6b. Worst tiles of {best}', 'worst_tiles.png')
""")

md(r"""
## 7. Other approaches we tried (a different task, so not in the ranking)
- **Crop classifiers (A, B):** grade a building when its outline is already given (taken from the labels), so they skip the hard part of finding buildings.
  Their numbers are per building, not per pixel, and cannot be compared with the xView2 score.
- **YOLO (instance segmentation):** finds buildings as separate objects. On 512 px tiles it found too few of the densely packed buildings (low recall), so it was
  not developed further.
""")

code(r"""
other = []
for run, name in [('A_r18_official', 'A: crop classifier, after image only'), ('B_r18_official', 'B: crop classifier, before + after')]:
    f = RUNS / run / 'test_metrics.json'
    if f.exists():
        t = json.loads(f.read_text())
        other.append(dict(model=name, measure='macro F1 over buildings (outlines given)', value=t['macro_f1']))
for run, name in [('Y_building_n512', 'YOLO nano: buildings'), ('Y_damage_n512', 'YOLO nano: damage classes')]:
    f = RUNS / 'yolo' / run / 'results.csv'
    if f.exists():
        r = pd.read_csv(f); r.columns = r.columns.str.strip()
        other.append(dict(model=name, measure='best mask mAP50 (validation)', value=r['metrics/mAP50(M)'].max()))
pd.DataFrame(other)
""")

md(r"""
## 8. Conclusion
""")

code(r"""
fresh = check['fresh hold score']
lead = fresh.drop('R', errors='ignore').idxmax()
txt = [f"- **Best of our models on hold: {lead} ({MODELS.name[lead]})**, score {fresh[lead]:.3f}; on test {SCORES.test.get(lead, float('nan')):.3f}."]
if 'M2' in SCORES.index and 'M4' in SCORES.index:
    txt.append(f"- Reading the before image the Siamese way is the largest single gain: {SCORES.test['M2']:.3f} (after only) to {SCORES.test['M4']:.3f}.")
if 'M8' in ROB.columns and 'M6' in ROB.columns:
    k = next((c for c in ROB.index if c.startswith('shift 16')), None)
    if k:
        txt.append(f"- Misalignment augmentation keeps the score when images do not line up: {k}: {ROB.loc[k, 'M8']:.3f} with it (M8) against {ROB.loc[k, 'M6']:.3f} without (M6), at the same clean score.")
if 'R' in fresh.index:
    txt.append(f"- The published recipe (R, checkpoint epoch {check.loc['R', 'checkpoint epoch']}) scores {fresh['R']:.3f} on hold, against {fresh[lead]:.3f} for {lead}.")
txt.append('- Every model was trained once; the final model needs three seeds and results on unseen disasters (E19) before its number is final.')
display(Markdown('\n'.join(txt)))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    c["source"] = c["source"].splitlines(keepends=True)
out = Path(__file__).with_name("ablation_study.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
