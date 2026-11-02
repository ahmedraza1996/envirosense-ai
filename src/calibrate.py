"""Temperature scaling of the damage head, reliability and coverage-risk on held-out validation pairs (control V4, work package WP-M5).

The 10% validation pairs of the training pool (the same split as seg_benchmark, seed 0) are used, never the test or hold partitions. On target
building pixels the damage logits are divided by one temperature T chosen to minimise the negative log-likelihood; argmax, and so every class
map and score, is unchanged. Reported: expected calibration error (15 bins) before and after, and a coverage-risk table (the share of building
pixels kept when pixels below a confidence threshold are sent to review, and the error rate among those kept).

  uv run --no-sync python src/calibrate.py --run S_r34_paired_ext --gpu 1 [--pairs 200]
Writes runs/<run>/calibration.json; the app (api/engines.py) applies "temperature" only when the file says "apply": true (ECE lowered by 0.005 or more).
"""
import argparse
import json

import numpy as np
import torch

from seg_benchmark import ROOT, Pairs, SiameseUNet, list_pairs

BINS = 15
APPLY_MIN_GAIN = 0.005   # the temperature is applied by the app only when it lowers the calibration error by at least this much


def ece(conf, correct, bins=BINS):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--gpu-mem-frac", type=float, default=0.2)
    p.add_argument("--pairs", type=int, default=200)
    p.add_argument("--per-tile", type=int, default=20000, help="building pixels sampled per tile")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    dev = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac, dev)
    pool = list_pairs("train") + list_pairs("tier3")
    rng = np.random.default_rng(a.seed)
    val_idx = sorted(rng.choice(len(pool), int(0.1 * len(pool)), replace=False).tolist())
    val = [pool[i] for i in val_idx]
    items = val[:: max(1, len(val) // a.pairs)][: a.pairs]
    ck = torch.load(ROOT / "runs" / a.run / "best.pt", map_location="cpu", weights_only=False)
    net = SiameseUNet(ck["args"]["encoder"], mode=ck["args"]["mode"])
    net.load_state_dict(ck["model"])
    net = net.to(dev).eval()
    samp = np.random.default_rng(1)
    L, Y = [], []
    with torch.no_grad():
        for k, it in enumerate(items):
            pre, post, _, dmg_t, _ = Pairs([it], train=False)[0]
            _, d = net(pre[None].to(dev), post[None].to(dev))
            logit = d[0].permute(1, 2, 0).reshape(-1, 4).cpu()
            y = dmg_t.reshape(-1).numpy()
            on = np.nonzero(y > 0)[0]
            if len(on) == 0:
                continue
            on = samp.choice(on, min(a.per_tile, len(on)), replace=False)
            L.append(logit[on].numpy())
            Y.append(y[on] - 1)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1} of {len(items)} pairs", flush=True)
    logits, y = torch.from_numpy(np.concatenate(L)).float(), torch.from_numpy(np.concatenate(Y)).long()
    logt = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logt], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / logt.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    T = float(logt.exp())

    def stats(temp):
        pr = torch.softmax(logits / temp, 1)
        conf, pred = pr.max(1)
        ok = (pred == y).numpy().astype(float)
        return conf.numpy(), ok, float(torch.nn.functional.cross_entropy(logits / temp, y))

    cb, okb, nllb = stats(1.0)
    ca, oka, nlla = stats(T)
    table = []
    for tau in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        keep = ca >= tau
        table.append({"threshold": tau, "coverage": round(float(keep.mean()), 4), "error_rate_kept": round(float(1 - oka[keep].mean()), 4) if keep.any() else None})
    res = {"run": a.run, "temperature": round(T, 4), "n_pairs": len(items), "n_pixels": int(len(y)), "accuracy_pixels": round(float(oka.mean()), 4),
           "ece_before": round(ece(cb, okb), 4), "ece_after": round(ece(ca, oka), 4), "nll_before": round(nllb, 4), "nll_after": round(nlla, 4),
           "mean_confidence_before": round(float(cb.mean()), 4), "mean_confidence_after": round(float(ca.mean()), 4), "coverage_risk_after": table,
           "apply": bool(ece(cb, okb) - ece(ca, oka) >= APPLY_MIN_GAIN),
           "note": "validation pairs of the training pool (seed 0), target building pixels only; argmax is unchanged by temperature scaling"}
    (ROOT / "runs" / a.run / "calibration.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "coverage_risk_after"}, indent=1))
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
