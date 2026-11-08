"""Training augmentation for pre/post pairs, with the masks following the images.

One tile is a pre image, a post image, a building mask (loc) and a damage mask (dmg, 0 = none, 1..4 = class). The labels live in the POST frame.
Three kinds of change, each with its own rule for what happens to the masks:

  scene geometry   rotation by any angle, flip and zoom, applied to pre, post AND both masks with the same matrix. Images are interpolated, masks
                   are resampled by nearest neighbour so class ids are never blended. Ground outside the tile is empty in the images and unlabelled
                   (no building, damage ignored) in the masks.
  viewing angle    a perspective warp of the PRE image only (a different off-nadir angle, or registration that is not a plain shift). The post image
                   and the masks do not move: the model must still find the buildings in the post frame. (Shift, rotation and zoom of pre alone are the
                   older `misalign` step in seg_benchmark.py; both can be used together.)
  colour           brightness, contrast, gamma, per-channel gain (white balance), saturation, hue, noise, blur and haze, sampled independently for pre
                   and post because they are captured on different days under different light. Masks are untouched.

`sample` draws the parameters, `apply` uses them. They are separate so a run can be reproduced from its parameters and so the tests can fix them.
Everything here is training-only; nothing changes at inference.
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class AugConfig:
    rot_deg: float = 180.0      # rotation about the crop centre, uniform in +-rot_deg (180 = any orientation)
    quarter: bool = False       # rotate by a multiple of 90 degrees only (no interpolation, no empty corners); rot_deg is then ignored
    flip: bool = True
    zoom: float = 0.10          # zoom factor 1 +- zoom (ground resolution varies between captures)
    persp: float = 0.025        # pre-only perspective: each corner moves by up to this fraction of the crop
    persp_p: float = 0.5        # probability of a pre-only perspective warp
    color: float = 1.0          # strength of the colour changes (0 = none)
    noise_p: float = 0.3
    blur_p: float = 0.2
    haze_p: float = 0.15

    @staticmethod
    def preset(name: str, strength: float = 1.0) -> "AugConfig | None":
        if name == "none":
            return None
        if name == "robust":
            return AugConfig(color=strength, persp=0.025 * strength, zoom=0.10 * strength)
        if name == "colour":   # the original geometry (flip, quarter turns, crop inside the tile) plus independent colour changes of pre and post
            return AugConfig(quarter=True, zoom=0.0, persp=0.0, persp_p=0.0, color=strength)
        raise ValueError(f"unknown augmentation preset {name!r}")


def _around_one(rng, spread, strength):
    return 1.0 + rng.uniform(-spread, spread) * strength


def sample_photo(rng, cfg: AugConfig) -> dict:
    s = cfg.color
    return {"gain": [_around_one(rng, 0.08, s) for _ in range(3)], "alpha": _around_one(rng, 0.25, s), "beta": float(rng.uniform(-20, 20) * s),
            "gamma": float(np.exp(rng.uniform(-0.25, 0.25) * s)), "sat": _around_one(rng, 0.35, s), "hue": float(rng.uniform(-8, 8) * s),
            "noise": float(rng.uniform(2, 8) * s) if rng.random() < cfg.noise_p * min(s, 1) else 0.0,
            "blur": float(rng.uniform(0.6, 1.6)) if rng.random() < cfg.blur_p * min(s, 1) else 0.0,
            "haze": float(rng.uniform(0.05, 0.25)) if rng.random() < cfg.haze_p * min(s, 1) else 0.0}


def sample(cfg: AugConfig, rng: np.random.Generator, crop: int, tile: int = 1024) -> dict:
    """Parameters of one augmentation: where the crop is taken, how the scene is rotated, flipped and zoomed, the pre-only perspective
    (corner offsets in pixels of the crop) and the colour change of each image."""
    if cfg.quarter and cfg.zoom == 0:   # the crop stays inside the tile, as in the original pipeline
        cx, cy = (float(rng.integers(0, tile - crop + 1)) + (crop - 1) / 2 for _ in range(2))
    else:
        margin = int(crop * 0.4)
        cx, cy = (float(rng.uniform(margin, tile - margin)) for _ in range(2))
    persp = None
    if cfg.persp > 0 and rng.random() < cfg.persp_p:
        persp = (rng.uniform(-cfg.persp, cfg.persp, (4, 2)) * crop).round(2).tolist()
    angle = float(90 * rng.integers(4)) if cfg.quarter else float(rng.uniform(-cfg.rot_deg, cfg.rot_deg))
    return {"centre": [cx, cy], "angle": angle, "zoom": _around_one(rng, cfg.zoom, 1.0),
            "flip": bool(cfg.flip and rng.random() < 0.5), "persp": persp, "pre": sample_photo(rng, cfg), "post": sample_photo(rng, cfg)}


def _scene_matrix(p: dict, crop: int) -> np.ndarray:
    m = cv2.getRotationMatrix2D(tuple(p["centre"]), p["angle"], p["zoom"])
    m[:, 2] += ((crop - 1) / 2 - p["centre"][0], (crop - 1) / 2 - p["centre"][1])   # the chosen centre (pixel-index coordinates) goes to the middle of the crop
    return m


def _warp(a, m, crop, interp, border=cv2.BORDER_CONSTANT):
    return cv2.warpAffine(np.ascontiguousarray(a), m, (crop, crop), flags=interp, borderMode=border, borderValue=0)


def photo(img: np.ndarray, p: dict, rng: np.random.Generator) -> np.ndarray:
    """Colour change of one image (float32 RGB 0..255 in, float32 out). `rng` only draws the noise."""
    x = np.clip(img.astype(np.float32) * np.asarray(p["gain"], np.float32) * p["alpha"] + p["beta"], 0, 255)
    x = 255.0 * (x / 255.0) ** p["gamma"]
    if abs(p["sat"] - 1) > 1e-3 or abs(p["hue"]) > 1e-3:
        hsv = cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + p["hue"] / 2) % 180                     # OpenCV hue is 0..179 (degrees / 2)
        hsv[..., 1] = np.clip(hsv[..., 1] * p["sat"], 0, 255)
        x = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    if p["blur"] > 0:
        x = cv2.GaussianBlur(x, (0, 0), p["blur"])
    if p["haze"] > 0:
        x = (1 - p["haze"]) * x + p["haze"] * 215.0
    if p["noise"] > 0:
        x = x + rng.normal(0, p["noise"], x.shape).astype(np.float32)
    return np.clip(x, 0, 255).astype(np.float32)


def apply(pre, post, loc, dmg, p: dict, crop: int, rng: np.random.Generator | None = None):
    """Apply sampled parameters. pre, post: HxWx3 uint8 RGB; loc, dmg: HxW uint8. Returns float32 images and uint8 masks of size crop."""
    rng = rng or np.random.default_rng(0)
    m = _scene_matrix(p, crop)
    post_o, pre_o = _warp(post, m, crop, cv2.INTER_LINEAR), _warp(pre, m, crop, cv2.INTER_LINEAR)
    loc_o, dmg_o = _warp(loc, m, crop, cv2.INTER_NEAREST), _warp(dmg, m, crop, cv2.INTER_NEAREST)
    if p["flip"]:
        post_o, pre_o, loc_o, dmg_o = (a[:, ::-1] for a in (post_o, pre_o, loc_o, dmg_o))
    if p["persp"] is not None:                                                # pre only: the labels stay in the post frame
        src = np.float32([[0, 0], [crop, 0], [crop, crop], [0, crop]])
        h = cv2.getPerspectiveTransform(src, src + np.float32(p["persp"]))
        pre_o = cv2.warpPerspective(np.ascontiguousarray(pre_o), h, (crop, crop), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return photo(pre_o, p["pre"], rng), photo(post_o, p["post"], rng), np.ascontiguousarray(loc_o), np.ascontiguousarray(dmg_o)


def describe(p: dict) -> str:
    return (f"rotate {p['angle']:+.0f} deg, zoom {p['zoom']:.2f}, flip {p['flip']}, pre perspective {'yes' if p['persp'] else 'no'}; "
            f"pre colour: brightness x{p['pre']['alpha']:.2f} gamma {p['pre']['gamma']:.2f} sat {p['pre']['sat']:.2f}; "
            f"post colour: brightness x{p['post']['alpha']:.2f} gamma {p['post']['gamma']:.2f} sat {p['post']['sat']:.2f}")


config_dict = asdict
