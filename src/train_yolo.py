"""Train an Ultralytics YOLO-seg model on xBD post-event tiles (see make_yolo_data.py for the datasets).

  --task building : 1 class, the building finder that feeds the damage classifiers when no footprints exist
  --task damage   : 4 damage classes, a direct post-only detect-and-grade baseline
Conservative defaults for the 2x Tesla P40 server: small batch, FP32 (no useful FP16 on Pascal), no RAM caching.
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
# PyTorch 2.14 routes some ops (e.g. bmm outer products in the YOLO loss) to Triton kernels, which need a C
# compiler this server lacks; keep the standard CUDA kernels.
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["building", "damage"], required=True)
    p.add_argument("--weights", default="yolo26n-seg.pt")
    p.add_argument("--name", required=True)
    p.add_argument("--data-dir", default="yolo512", help="data/<dir>/<task>.yaml")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="0")
    p.add_argument("--gpu-mem-frac", type=float, default=0.6, help="hard cap on this process's share of GPU memory")
    p.add_argument("--fraction", type=float, default=1.0, help="share of training images to use")
    a = p.parse_args()

    # Server safety: exceeding the cap raises OOM inside this job instead of exhausting the card.
    torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac, int(a.device))
    model = YOLO(str(ROOT / ".cache" / "ultralytics" / a.weights))
    model.train(
        data=str(ROOT / "data" / a.data_dir / f"{a.task}.yaml"),
        epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers, device=a.device,
        amp=False, cache=False, fraction=a.fraction,
        max_det=1000,             # dense tiles hold hundreds of buildings
        degrees=0, flipud=0.5,    # overhead imagery: vertical flips are valid
        patience=10, seed=0, deterministic=False,
        project=str(ROOT / "runs" / "yolo"), name=a.name, exist_ok=True, plots=True,
    )


if __name__ == "__main__":
    main()
