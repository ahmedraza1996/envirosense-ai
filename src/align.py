"""Before/after co-registration by phase correlation (translation only).

Images are smoothed and halved first: phase correlation weights all frequencies equally, so fine detail and JPEG
noise can bury the true peak. On xBD hold tiles this recovers injected 8 px offsets and shows the pairs themselves
are 1-25 px misregistered. Same method as the app's upload pipeline (app/api/imagery.py).
"""
import cv2
import numpy as np

MIN_RESPONSE = 0.05     # weaker peaks are not trusted (scene changed too much)
MAX_SHIFT_PX = 48


def estimate_shift(pre: np.ndarray, post: np.ndarray):
    """(dx, dy, response): translation of pre relative to post, in pixels."""
    def prep(img):
        g = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)
        return cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    a, b = prep(post), prep(pre)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    return 2 * float(dx), 2 * float(dy), float(resp)


def align_pre(pre: np.ndarray, post: np.ndarray):
    """Pre image moved onto post when the measured shift is trustworthy; returns (pre, (dx, dy, response, applied))."""
    dx, dy, resp = estimate_shift(pre, post)
    ok = resp >= MIN_RESPONSE and np.hypot(dx, dy) <= MAX_SHIFT_PX
    if ok:
        h, w = pre.shape[:2]
        pre = cv2.warpAffine(np.ascontiguousarray(pre), np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return pre, (dx, dy, resp, ok)


def align_post(pre: np.ndarray, post: np.ndarray):
    """Post image moved onto pre (xBD labels share one geometry for both phases and fit the pre image: measured on the hold split,
    label outlines sit a median 0.8 px from the before image's edges and 2.0-2.6 px from the after image's; app/scripts/measure_alignment.py)."""
    dx, dy, resp = estimate_shift(pre, post)
    ok = resp >= MIN_RESPONSE and np.hypot(dx, dy) <= MAX_SHIFT_PX
    if ok:
        h, w = post.shape[:2]
        post = cv2.warpAffine(np.ascontiguousarray(post), np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return post, (dx, dy, resp, ok)
