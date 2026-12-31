"""CenterPoint (Yin et al., CVPR 2021) on pillars: objects are points, not anchors.

Shares the pillar network with PointPillars and only replaces the head: one heatmap per class
marks object centres, and 8 more maps hold the offset, height, log size and heading there.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .pointpillars import PillarNetwork

CELL = 0.32                                                # metres per output cell
ORIGIN = np.array([0.0, -39.68])
SHAPE = (248, 216)


def _head(cout, bias=0.0):
    head = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64),
                         nn.ReLU(), nn.Conv2d(64, cout, 1))
    nn.init.constant_(head[-1].bias, bias)
    return head


class CenterPoint(PillarNetwork):
    outputs = ('heat', 'reg')

    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Conv2d(384, 64, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(64), nn.ReLU())
        self.heat = _head(3, bias=-2.19)                   # start at 10 % probability
        self.reg = _head(8)                                # dx, dy, z, log l, w, h, sin, cos

    def raw(self, pillars, index, batch=1):
        x = self.shared(self.features(pillars, index, batch))
        return self.heat(x), self.reg(x)

    def forward(self, pillars, index):
        heat, reg = self.raw(pillars, index)
        heat = heat.sigmoid()
        # A 3x3 max-pool replaces most of non-maximum suppression: only peaks survive.
        peak = heat * (F.max_pool2d(heat, 3, 1, 1) == heat).to(heat.dtype)
        return peak[0], reg[0]


def gaussian_radius(length, width, overlap=0.1):
    """Shift in cells after which a box still overlaps itself by `overlap` (CornerNet)."""
    b, p = length + width, length * width
    r1 = (b - np.sqrt(b * b - 4 * p * (1 - overlap) / (1 + overlap))) / 2
    r2 = (2 * b - np.sqrt(4 * b * b - 16 * (1 - overlap) * p)) / 8
    r3 = (-2 * overlap * b + np.sqrt(4 * overlap ** 2 * b * b + 16 * overlap * (1 - overlap) * p)) \
        / (8 * overlap)
    return max(2, int(min(r1, r2, r3)))


def targets(boxes, labels):
    """Training targets for one frame. boxes: [N, 7] x, y, z, l, w, h, yaw."""
    H, W = SHAPE
    heat, reg = np.zeros((3, H, W), np.float32), np.zeros((8, H, W), np.float32)
    mask = np.zeros((H, W), np.float32)
    for (x, y, z, length, w, h, yaw), c in zip(boxes, labels):
        fx, fy = (np.array([x, y]) - ORIGIN) / CELL
        cx, cy = int(np.floor(fx)), int(np.floor(fy))
        if not (0 <= cx < W and 0 <= cy < H):
            continue
        r = gaussian_radius(length / CELL, w / CELL)
        yy, xx = np.ogrid[max(0, cy - r):min(H, cy + r + 1), max(0, cx - r):min(W, cx + r + 1)]
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * ((2 * r + 1) / 6) ** 2))
        part = heat[c, yy[0, 0]:yy[-1, 0] + 1, xx[0, 0]:xx[0, -1] + 1]
        np.maximum(part, g, out=part)
        reg[:, cy, cx] = [fx - cx, fy - cy, z, np.log(length), np.log(w), np.log(h),
                          np.sin(yaw), np.cos(yaw)]
        mask[cy, cx] = 1
    return heat, reg, mask


def loss(heat, reg, heat_t, reg_t, mask, reg_weight=2.0):
    """Penalty-reduced focal loss on the heatmap plus L1 at the object centres."""
    logit = heat.float()
    p, pos, n = logit.sigmoid(), heat_t.eq(1), mask.sum().clamp(min=1)
    focal = torch.where(pos, -(1 - p) ** 2 * F.logsigmoid(logit),
                        -(1 - heat_t) ** 4 * p ** 2 * F.logsigmoid(-logit)).sum() / n
    l1 = ((reg.float() - reg_t).abs() * mask[:, None]).sum() / n
    return focal + reg_weight * l1, focal.detach(), l1.detach()
