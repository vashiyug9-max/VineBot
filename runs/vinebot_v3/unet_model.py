"""
FusionUNet: camera + LiDAR local occupancy at 128 x 128 (same inputs, target and output as FusionOccNet128).

Why: FusionOccNet squeezes everything through 8 x 8 and rebuilds the grid with transposed convs, so it
loses detail it was given (on real M2DGR data the model without cameras scored BELOW its own sparse LiDAR
input). Here the LiDAR grid keeps a full-resolution path:

  geometry encoder  geo (3, 64, 64) -> upsampled to 128 -> 128 / 64 / 32 / 16 / 8 feature maps (skips)
  camera branch     identical to FusionOccNet (ResNet-18 trunk -> 2 x 8 sectors -> MLP -> 64 x 8 x 8 map),
                    parameter names unchanged, so FusionOccNet checkpoints load into it
  bottleneck        concat camera + geometry at 8 x 8
  decoder           U-Net: upsample, concat skip, conv, back to 128 x 128
  LiDAR prior       output = decoder + scale * (lidar - 0.5) * 2 * prior * available: at the start the net
                    already predicts what the LiDAR sees (free +prior / occupied -prior / unknown 0 logit; default 2) and only has to
                    learn corrections (mainly: obstacles the sparse LiDAR missed, using the cameras)

Output: free-space logit (B, 1, 128, 128), forward = top row, as everywhere else in the pipeline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from robo_project.ml.fusion.fusion_model import conv_bn


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(conv_bn(cin + cskip, cout), conv_bn(cout, cout))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class FusionUNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.3, out_grid: int = 128, prior: float = 2.0):
        super().__init__()
        self.out_grid, self.prior = out_grid, prior
        r = resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.cam_reduce = nn.Sequential(nn.Conv2d(512, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
                                        nn.AdaptiveAvgPool2d((2, 8)))
        self.cam_to_map = nn.Sequential(nn.Flatten(), nn.Linear(128 * 2 * 8, 1024), nn.ReLU(inplace=True),
                                        nn.Dropout(dropout), nn.Linear(1024, 64 * 8 * 8), nn.ReLU(inplace=True))
        self.e0 = nn.Sequential(conv_bn(3, 32), conv_bn(32, 32))       # 128
        self.e1 = conv_bn(32, 64, 2)                                   # 64
        self.e2 = conv_bn(64, 128, 2)                                  # 32
        self.e3 = conv_bn(128, 128, 2)                                 # 16
        self.e4 = conv_bn(128, 192, 2)                                 # 8
        self.mid = nn.Sequential(conv_bn(192 + 64, 256), conv_bn(256, 256))
        self.u3 = Up(256, 128, 128)
        self.u2 = Up(128, 128, 96)
        self.u1 = Up(96, 64, 64)
        self.u0 = Up(64, 32, 32)
        self.head = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.head.weight)                               # start = pure LiDAR prior
        nn.init.zeros_(self.head.bias)
        self.prior_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, pano, geo):
        g = F.interpolate(geo, size=(self.out_grid, self.out_grid), mode="nearest")
        s0 = self.e0(g)
        s1 = self.e1(s0)
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        cam = self.cam_to_map(self.cam_reduce(self.trunk(pano))).view(-1, 64, 8, 8)
        x = self.mid(torch.cat([s4, cam], dim=1))
        x = self.u0(self.u1(self.u2(self.u3(x, s3), s2), s1), s0)
        prior = (g[:, :1] - 0.5) * 2.0 * self.prior * g[:, 2:3]        # LiDAR free +p / occupied -p / unknown 0
        return self.head(x) + self.prior_scale * prior
