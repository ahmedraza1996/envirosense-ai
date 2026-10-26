"""Model A (post-only) and model B (paired, shared encoder) with identical encoders and heads."""
import torch
import torch.nn as nn
import torchvision

ARCHS = {
    "resnet18": (torchvision.models.resnet18, torchvision.models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (torchvision.models.resnet50, torchvision.models.ResNet50_Weights.IMAGENET1K_V2),
}


def make_encoder(arch: str, in_ch: int, pretrained: bool = True) -> tuple[nn.Module, int]:
    fn, weights = ARCHS[arch]
    net = fn(weights=weights if pretrained else None)
    if in_ch != 3:  # extra mask channel: copy RGB filters, start the new channel at zero
        old = net.conv1
        net.conv1 = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        with torch.no_grad():
            net.conv1.weight.zero_()
            net.conv1.weight[:, :3] = old.weight
    dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, dim


def head(in_dim: int, n_classes: int = 4) -> nn.Module:
    return nn.Sequential(nn.Linear(in_dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(512, n_classes))


class PostOnly(nn.Module):
    """Model A: sees only the post-event crop."""

    def __init__(self, arch: str, in_ch: int, pretrained: bool = True):
        super().__init__()
        self.encoder, dim = make_encoder(arch, in_ch, pretrained)
        self.head = head(dim)

    def forward(self, post, pre=None):
        return self.head(self.encoder(post))


class Paired(nn.Module):
    """Model B: one shared encoder applied to pre and post crops, features fused, then classified."""

    def __init__(self, arch: str, in_ch: int, fusion: str = "concat_diff", pretrained: bool = True):
        super().__init__()
        self.encoder, dim = make_encoder(arch, in_ch, pretrained)
        self.fusion = fusion
        self.head = head(dim * (3 if fusion == "concat_diff" else 2))

    def forward(self, post, pre):
        f = self.encoder(torch.cat([pre, post]))  # one pass through the shared weights
        fpre, fpost = f.chunk(2)
        parts = [fpre, fpost] + ([torch.abs(fpost - fpre)] if self.fusion == "concat_diff" else [])
        return self.head(torch.cat(parts, dim=1))
