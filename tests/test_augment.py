"""The training augmentation moves the masks with the images, never blends class ids, and leaves the labels where the post image is."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import augment  # noqa: E402

CROP = 256


def scene(seed=0):
    """A 1024 tile with bright rectangles on dark ground: the building mask is exactly where the post image is bright, and each rectangle has a damage class."""
    rng = np.random.default_rng(seed)
    post = np.full((1024, 1024, 3), 30, np.uint8)
    loc, dmg = np.zeros((1024, 1024), np.uint8), np.zeros((1024, 1024), np.uint8)
    for k in range(60):
        y, x = rng.integers(40, 940, 2)
        h, w = rng.integers(30, 70, 2)
        post[y:y + h, x:x + w] = 220
        loc[y:y + h, x:x + w] = 1
        dmg[y:y + h, x:x + w] = 1 + k % 4
    return post.copy(), post, loc, dmg


def params(**kw):
    p = {"centre": [511.5, 511.5], "angle": 0.0, "zoom": 1.0, "flip": False, "persp": None,
         "pre": dict(gain=[1, 1, 1], alpha=1.0, beta=0.0, gamma=1.0, sat=1.0, hue=0.0, noise=0.0, blur=0.0, haze=0.0)}
    p["post"] = dict(p["pre"])
    p.update(kw)
    return p


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def test_identity_is_the_plain_crop():
    pre, post, loc, dmg = scene()
    o_pre, o_post, o_loc, o_dmg = augment.apply(pre, post, loc, dmg, params(), CROP)
    sl = (slice(512 - CROP // 2, 512 + CROP // 2),) * 2
    assert np.array_equal(o_loc, loc[sl]) and np.array_equal(o_dmg, dmg[sl]) and np.allclose(o_post, post[sl], atol=1)


@pytest.mark.parametrize("angle", [0, 17, 45, 90, 133, 180, -60])
@pytest.mark.parametrize("zoom", [0.9, 1.0, 1.1])
@pytest.mark.parametrize("flip", [False, True])
def test_the_masks_follow_the_images_under_rotation_zoom_and_flip(angle, zoom, flip):
    pre, post, loc, dmg = scene(1)
    p = params(angle=float(angle), zoom=zoom, flip=flip, centre=[500.0, 430.0])
    o_pre, o_post, o_loc, o_dmg = augment.apply(pre, post, loc, dmg, p, CROP)
    bright = o_post[..., 0] > 125
    assert iou(bright, o_loc > 0) > 0.93                                    # the mask is where the buildings are in the rotated image
    assert set(np.unique(o_dmg)) <= {0, 1, 2, 3, 4}                          # nearest neighbour: no blended class ids
    assert not ((o_dmg > 0) & (o_loc == 0)).any()                            # damage never labelled outside a building
    assert np.array_equal(o_pre, o_post)                                     # pre and post move together when only the scene geometry changes


def test_a_quarter_turn_is_exactly_numpy_rot90():
    pre, post, loc, dmg = scene(2)
    sl = (slice(512 - CROP // 2, 512 + CROP // 2),) * 2
    o = augment.apply(pre, post, loc, dmg, params(angle=90.0), CROP)[2]
    assert np.array_equal(o > 0, np.rot90(loc[sl]) > 0)                          # cv2 rotates counter-clockwise, like np.rot90


def test_ground_outside_the_tile_is_empty_and_unlabelled():
    pre, post, loc, dmg = scene(3)
    p = params(angle=30.0, centre=[40.0, 40.0])                              # window hangs over the corner of the tile
    o_pre, o_post, o_loc, o_dmg = augment.apply(pre, post, loc, dmg, p, CROP)
    empty = o_post.max(-1) == 0
    assert empty.mean() > 0.3 and not (o_loc[empty] > 0).any() and not (o_dmg[empty] > 0).any()


def test_perspective_moves_only_the_pre_image_and_the_labels_stay_in_the_post_frame():
    pre, post, loc, dmg = scene(4)
    base = augment.apply(pre, post, loc, dmg, params(), CROP)
    warped = augment.apply(pre, post, loc, dmg, params(persp=[[6, 4], [-5, 6], [4, -6], [-4, -3]]), CROP)
    assert np.array_equal(base[1], warped[1]) and np.array_equal(base[2], warped[2]) and np.array_equal(base[3], warped[3])
    assert np.abs(base[0] - warped[0]).mean() > 1.0                          # the pre image did change


def test_colour_changes_never_touch_the_masks_and_differ_between_pre_and_post():
    pre, post, loc, dmg = scene(5)
    rng = np.random.default_rng(7)
    cfg = augment.AugConfig(rot_deg=0, flip=False, zoom=0.0, persp=0.0, color=1.0, noise_p=1.0, blur_p=1.0, haze_p=1.0)
    p = augment.sample(cfg, rng, CROP)
    p["angle"], p["zoom"], p["flip"], p["centre"] = 0.0, 1.0, False, [511.5, 511.5]
    o_pre, o_post, o_loc, o_dmg = augment.apply(pre, post, loc, dmg, p, CROP, rng)
    sl = (slice(512 - CROP // 2, 512 + CROP // 2),) * 2
    assert np.array_equal(o_loc, loc[sl]) and np.array_equal(o_dmg, dmg[sl])
    assert o_pre.min() >= 0 and o_pre.max() <= 255 and o_post.dtype == np.float32
    assert np.abs(o_pre - o_post).mean() > 1.0                               # independent colour change for the two dates


def test_sampling_is_reproducible_and_covers_all_orientations():
    cfg = augment.AugConfig.preset("robust")
    a, b = augment.sample(cfg, np.random.default_rng(3), CROP), augment.sample(cfg, np.random.default_rng(3), CROP)
    assert a == b
    angles = [augment.sample(cfg, np.random.default_rng(i), CROP)["angle"] for i in range(400)]
    assert min(angles) < -150 and max(angles) > 150                          # any orientation, not only quarter turns
    assert augment.AugConfig.preset("none") is None
    with pytest.raises(ValueError):
        augment.AugConfig.preset("wild")


def test_pairs_without_aug_keep_the_original_path():
    """With aug=None the dataset does what it did for E13 to E16 (same calls, same random numbers); a queued run of an earlier experiment is unaffected."""
    import inspect
    sys.modules.pop("seg_benchmark", None)
    src = inspect.getsource(__import__("seg_benchmark").Pairs.__getitem__)
    assert "if self.aug is not None" in src and "rng.integers(0, 1024 - self.crop + 1, 2)" in src and "rng.uniform(0.85, 1.15)" in src


def test_colour_preset_keeps_the_crop_inside_the_tile_and_only_quarter_turns():
    cfg = augment.AugConfig.preset("colour", 0.5)
    rng = np.random.default_rng(3)
    ones = np.ones((1024, 1024), np.uint8)
    img = np.full((1024, 1024, 3), 100, np.uint8)
    for _ in range(200):
        p = augment.sample(cfg, rng, 512)
        assert p["angle"] in (0.0, 90.0, 180.0, 270.0) and p["zoom"] == 1.0 and p["persp"] is None
        _, _, loc, dmg = augment.apply(img, img, ones, ones, p, 512, rng)
        assert loc.min() == 1 and dmg.min() == 1          # no empty ground: the crop never leaves the tile
