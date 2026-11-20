"""ResNet-18 U-Net and matched seed-specific initialization."""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights,resnet18
from .settings import *
_INIT={}

class UpBlock(nn.Module):

    def __init__(self, incoming, skip, outgoing):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(incoming + skip, outgoing, 3, padding=1, bias=False), nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True), nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False), nn.GroupNorm(8, outgoing), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat((x, skip), dim=1))

class BloomUNet(nn.Module):

    def __init__(self, pretrained, in_ch=6):
        super().__init__()
        self.in_ch = in_ch
        e = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        stem = nn.Conv2d(in_ch, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                stem.weight.zero_()
                stem.weight[:, 0].copy_(e.conv1.weight[:, 2])
                stem.weight[:, 1].copy_(e.conv1.weight[:, 1])
        self.stem = nn.Sequential(stem, e.bn1, e.relu)
        self.pool = e.maxpool
        self.enc1, self.enc2 = (e.layer1, e.layer2)
        self.enc3, self.enc4 = (e.layer3, e.layer4)
        self.up3 = UpBlock(512, 256, 128)
        self.up2 = UpBlock(128, 128, 64)
        self.up1 = UpBlock(64, 64, 32)
        self.up0 = UpBlock(32, 64, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        s0 = self.stem(image)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        z = self.up3(self.enc4(s3), s3)
        z = self.up2(z, s2)
        z = self.up1(z, s1)
        z = self.up0(z, s0)
        return F.interpolate(self.head(z), size=image.shape[-2:], mode='bilinear', align_corners=False)[:, 0]

def initial_state(seed, in_ch=6):
    if (seed, 6) not in _INIT:
        torch.manual_seed(seed)
        _INIT[seed, 6] = copy.deepcopy(BloomUNet(pretrained=True).state_dict())
    if (seed, in_ch) not in _INIT:
        state = copy.deepcopy(_INIT[seed, 6])
        w = state['stem.0.weight']
        assert not w[:, 2:].any(), 'reference recipe: only the B2/B3 stem filters are nonzero'
        state['stem.0.weight'] = torch.cat([w[:, :2], w.new_zeros(w.shape[0], in_ch - 2, *w.shape[2:])], dim=1)
        _INIT[seed, in_ch] = state
    return _INIT[seed, in_ch]

def check_init_identity(seed=SCREEN_SEED):
    x = torch.randn(2, 2 * N_BANDS, 32, 32, generator=torch.Generator().manual_seed(0))
    six = [BAND_POSITIONS.index(b) for b in BAND_SETS['no_B4B5']]
    outputs = {}
    with torch.no_grad():
        for in_ch, inputs in [(6, x[:, six]), (N_BANDS, x[:, :N_BANDS]), (2 * N_BANDS, x)]:
            model = BloomUNet(pretrained=False, in_ch=in_ch)
            model.load_state_dict(initial_state(seed, in_ch))
            outputs[in_ch] = model.eval()(inputs)
    return max((float((outputs[c] - outputs[6]).abs().max()) for c in (N_BANDS, 2 * N_BANDS)))
