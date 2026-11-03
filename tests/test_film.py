"""Hazard-type conditioning and the event-held-out folds: the conditioned network starts as the plain one, hazard changes the output only through the
modulation, old checkpoints still load, folds never share an event between training and scoring, and pooled counts equal the whole-set score."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import seg_benchmark as sb  # noqa: E402


def nets():
    torch.manual_seed(0)
    plain = sb.SiameseUNet("resnet18", mode="paired", pretrained=False).eval()
    cond = sb.SiameseUNet("resnet18", mode="paired", film=True, pretrained=False).eval()
    cond.load_state_dict(plain.state_dict(), strict=False)
    return plain, cond


def test_conditioned_network_starts_as_the_plain_one():
    plain, cond = nets()
    pre, post = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        a, b = plain(pre, post), cond(pre, post, torch.tensor([1, 4]))
    assert torch.allclose(a[0], b[0], atol=1e-6) and torch.allclose(a[1], b[1], atol=1e-6)


def test_old_checkpoint_loads_into_conditioned_network_with_only_film_keys_missing():
    plain, cond = nets()
    r = cond.load_state_dict(plain.state_dict(), strict=False)
    assert r.unexpected_keys == [] and all(k.startswith("film.") for k in r.missing_keys)
    assert plain.film is None and not any(k.startswith("film.") for k in plain.state_dict())


def test_hazard_matters_only_through_the_modulation_and_none_means_unknown():
    _, cond = nets()
    for m in (cond.film.gamma[-1], cond.film.beta[-1]):
        torch.nn.init.normal_(m.weight, std=0.3)
    pre, post = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        fire = cond(pre, post, torch.tensor([1, 1]))[1]
        flood = cond(pre, post, torch.tensor([2, 2]))[1]
        none = cond(pre, post, None)[1]
        unknown = cond(pre, post, torch.tensor([0, 0]))[1]
    assert not torch.allclose(fire, flood)
    assert torch.allclose(none, unknown)


def test_hazard_conditioning_needs_the_paired_mode():
    with pytest.raises(ValueError):
        sb.SiameseUNet("resnet18", mode="post", film=True, pretrained=False)


def test_peril_batch_drops_and_masks_unseen_hazards():
    info = {"a": ("ev1", 1, 0, "train"), "b": ("ev2", 4, 1, "train")}
    assert sb.peril_batch(["a", "b", "zz"], info, "cpu").tolist() == [1, 4, 0]
    assert sb.peril_batch(["a", "b"], info, "cpu", seen={1}).tolist() == [1, 0]     # hazard never in training -> unknown
    np.random.seed(0)
    assert sb.peril_batch(["a"] * 2000, info, "cpu", drop=0.25).eq(0).float().mean() == pytest.approx(0.25, abs=0.04)


def test_folds_are_disjoint_by_event_and_cover_every_pair_once():
    info = sb.pair_info()
    events = {}
    for pid, (ev, _, fold, _) in info.items():
        events.setdefault(ev, set()).add(fold)
    assert all(len(f) == 1 for f in events.values()), "an event is split over folds"
    assert {"socal-fire", "woolsey-fire"} and events["socal-fire"] == events["woolsey-fire"]     # one real fire, one fold
    assert sorted(set().union(*events.values())) == [0, 1, 2, 3, 4]
    assert len(info) == 11034


def test_pooled_counts_equal_whole_set_score():
    rng = np.random.default_rng(1)
    whole, parts = sb.XView2Score(), [sb.XView2Score() for _ in range(3)]
    for i in range(12):
        loc_p, loc_t = rng.integers(0, 2, (2, 32, 32))
        dmg_p, dmg_t = rng.integers(1, 5, (32, 32)), rng.integers(0, 5, (32, 32)) * loc_t
        whole.add(loc_p, dmg_p, loc_t, dmg_t)
        parts[i % 3].add(loc_p, dmg_p, loc_t, dmg_t)
    pooled = sb.XView2Score()
    for p in parts:
        pooled.merge(sb.XView2Score.from_counts(p.counts()))
    assert pooled.result() == whole.result()
