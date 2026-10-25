"""Verify PyTorch supports the GPUs and measure ResNet-50 training throughput (FP32 vs FP16 autocast)."""
import time
import torch
import torchvision


def bench(dev: int, amp: bool, bs: int = 128, size: int = 128, warm: int = 5, iters: int = 20) -> float:
    torch.cuda.set_device(dev)
    torch.backends.cudnn.benchmark = True
    model = torchvision.models.resnet50(num_classes=4).cuda().train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    x = torch.randn(bs, 3, size, size, device="cuda")
    y = torch.randint(0, 4, (bs,), device="cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for i in range(warm + iters):
        if i == warm:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    return bs * iters / (time.time() - t0)


print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| cuda runtime", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("arch list:", torch.cuda.get_arch_list())
n = torch.cuda.device_count()
for d in range(n):
    p = torch.cuda.get_device_properties(d)
    print(f"GPU{d}: {p.name} | sm_{p.major}{p.minor} | {p.total_memory / 2**30:.1f} GiB")
    a = torch.randn(2048, 2048, device=f"cuda:{d}")
    assert torch.isfinite(a @ a).all()
for d in range(n):
    for amp in (False, True):
        ips = bench(d, amp)
        print(f"GPU{d} resnet50 128px bs128 {'fp16-autocast' if amp else 'fp32'}: {ips:.0f} img/s")
