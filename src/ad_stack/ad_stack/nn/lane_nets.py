"""Lane detection networks in plain PyTorch. The layer names match the original repositories, so
that their checkpoints load directly.

UltraFast (Qin et al., "Ultra Fast Deep Lane Detection with Hybrid Anchor", TPAMI 2022): for a few
image rows and columns it only answers "where does lane k cross it?". Two linear layers do that.
ClrNet (Zheng et al., CVPR 2022, and CLRerNet, WACV 2024): starts from 192 straight candidate
lines and corrects each one three times, on finer and finer features along the line.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def _resnet(name):
    import torchvision
    net = getattr(torchvision.models, name)(weights=None)
    del net.fc
    return net


def _resnet_features(net, x):
    x = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
    c3 = net.layer2(x)
    c4 = net.layer3(c3)
    return c3, c4, net.layer4(c4)


# ------------------------------------------------------------------------ UFLDv2
class UltraFast(nn.Module):
    """grid: positions per row / column; anchors: number of rows / columns; 4 lanes."""

    def __init__(self, backbone='resnet18', size=(320, 1600), grid=(200, 100), anchors=(72, 81),
                 norm=True, lanes=4):
        super().__init__()
        self.shapes = [(grid[0], anchors[0], lanes), (grid[1], anchors[1], lanes),
                       (2, anchors[0], lanes), (2, anchors[1], lanes)]
        self.model = _resnet(backbone)
        width = size[0] // 32 * (size[1] // 32) * 8
        self.pool = nn.Conv2d(512, 8, 1)
        self.cls = nn.Sequential(nn.LayerNorm(width) if norm else nn.Identity(),
                                 nn.Linear(width, 2048), nn.ReLU(),
                                 nn.Linear(2048, sum(math.prod(s) for s in self.shapes)))

    def forward(self, x):
        """Position scores by row and by column, then presence scores by row and by column."""
        out = self.cls(self.pool(_resnet_features(self.model, x)[-1]).flatten(1))
        parts = out.split([math.prod(s) for s in self.shapes], 1)
        return [p.reshape(-1, *s) for p, s in zip(parts, self.shapes)]


# ------------------------------------------------------------------------ DLA-34
class _Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x, residual=None):
        out = self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))
        return (out + (x if residual is None else residual)).relu()


class _Root(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv, self.bn = nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout)

    def forward(self, *x):
        return self.bn(self.conv(torch.cat(x, 1))).relu()


class _Tree(nn.Module):
    """Deep layer aggregation: blocks joined like the leaves of a binary tree."""

    def __init__(self, levels, cin, cout, stride=1, level_root=False, root=0):
        super().__init__()
        root = (root or 2 * cout) + (cin if level_root else 0)
        if levels == 1:
            self.tree1, self.tree2 = _Block(cin, cout, stride), _Block(cout, cout)
            self.root = _Root(root, cout)
        else:
            self.tree1 = _Tree(levels - 1, cin, cout, stride)
            self.tree2 = _Tree(levels - 1, cout, cout, root=root + cout)
        self.levels, self.level_root = levels, level_root
        self.downsample = nn.MaxPool2d(stride, stride) if stride > 1 else None
        # Only the innermost trees use the shortcut.
        self.project = (nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
                        if cin != cout and levels == 1 else None)

    def forward(self, x, residual=None, children=None):
        children = [] if children is None else children
        bottom = self.downsample(x) if self.downsample else x
        if self.levels == 1:
            residual = self.project(bottom) if self.project else bottom
        if self.level_root:
            children.append(bottom)
        x1 = self.tree1(x, residual)
        if self.levels == 1:
            return self.root(self.tree2(x1), x1, *children)
        children.append(x1)
        return self.tree2(x1, children=children)


class Dla34(nn.Module):
    def __init__(self):
        super().__init__()

        def conv(cin, cout, k, stride):
            return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
                                 nn.BatchNorm2d(cout), nn.ReLU())
        self.base_layer, self.level0, self.level1 = (conv(3, 16, 7, 1), conv(16, 16, 3, 1),
                                                     conv(16, 32, 3, 2))
        self.level2 = _Tree(1, 32, 64, 2)
        self.level3 = _Tree(2, 64, 128, 2, True)
        self.level4 = _Tree(2, 128, 256, 2, True)
        self.level5 = _Tree(1, 256, 512, 2, True)

    def forward(self, x):
        x = self.level2(self.level1(self.level0(self.base_layer(x))))
        c3 = self.level3(x)
        c4 = self.level4(c3)
        return c3, c4, self.level5(c4)


# ------------------------------------------------------------------------ CLRNet
class _Conv(nn.Module):
    """Convolution, optionally with batch normalisation and ReLU."""

    def __init__(self, cin, cout, kernel, padding=0, norm=False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, padding=padding, bias=not norm)
        self.bn = nn.BatchNorm2d(cout) if norm else None

    def forward(self, x):
        x = self.conv(x)
        return x if self.bn is None else self.bn(x).relu()


class _Pyramid(nn.Module):
    def __init__(self, channels=(128, 256, 512), out=64):
        super().__init__()
        self.lateral_convs = nn.ModuleList(_Conv(c, out, 1) for c in channels)
        self.fpn_convs = nn.ModuleList(_Conv(out, out, 3, 1) for _ in channels)

    def forward(self, features):
        x = [conv(f) for conv, f in zip(self.lateral_convs, features)]
        for i in (2, 1):
            x[i - 1] = x[i - 1] + F.interpolate(x[i], size=x[i - 1].shape[2:], mode='nearest')
        return [conv(f) for conv, f in zip(self.fpn_convs, x)]


class _Gather(nn.Module):
    """Features along a line, plus what matches them anywhere else in the image."""

    def __init__(self, lines, samples, stages, c=64, mid=48):
        super().__init__()
        self.f_key = _Conv(c, c, 1, norm=True)
        self.f_query = nn.Sequential(nn.Conv1d(lines, lines, 1, groups=lines), nn.ReLU())
        self.f_value = nn.Conv2d(c, c, 1)
        self.W = nn.Conv1d(lines, lines, 1, groups=lines)
        self.convs = nn.ModuleList(_Conv(c, mid, (9, 1), (4, 0), True) for _ in range(stages))
        self.catconv = nn.ModuleList(_Conv(mid * (i + 1), c, (9, 1), (4, 0), True)
                                     for i in range(stages))
        self.fc, self.fc_norm = nn.Linear(samples * c, c), nn.LayerNorm(c)

    def forward(self, along, features, stage):
        x = self.catconv[stage](torch.cat([c(f) for c, f in zip(self.convs, along)], 1))
        x = self.fc_norm(self.fc(x.flatten(1))).relu().reshape(-1, *self.f_shape)
        key = F.interpolate(self.f_key(features), (10, 25)).flatten(2)
        value = F.interpolate(self.f_value(features), (10, 25)).flatten(2)
        match = (self.f_query(x) @ key / key.shape[1] ** 0.5).softmax(-1)
        return x + self.W(match @ value.transpose(1, 2))


class _LineHead(nn.Module):
    LINES, ROWS, SAMPLES, STAGES = 192, 72, 36, 3

    def __init__(self, size, upwards):
        super().__init__()
        self.h, self.w = size
        self.upwards = upwards
        self.prior_embeddings = nn.Embedding(self.LINES, 3)          # y, x, angle

        def linear():
            return nn.ModuleList([nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU()])
        self.reg_modules, self.cls_modules = linear(), linear()
        self.roi_gather = _Gather(self.LINES, self.SAMPLES, self.STAGES)
        self.roi_gather.f_shape = (self.LINES, 64)
        self.reg_layers, self.cls_layers = nn.Linear(64, self.ROWS + 4), nn.Linear(64, 2)
        rows = torch.linspace(0, 1, self.SAMPLES) * (self.ROWS - 1)
        self.register_buffer('rows', rows.long(), persistent=False)
        self.register_buffer('ys', torch.linspace(1, 0, self.ROWS), persistent=False)

    def line(self, p):
        """x (0..1) of a straight line in every row, from the bottom of the image upwards."""
        y0 = p[..., :1] if self.upwards else 1 - p[..., :1]          # position of the start
        rise = (y0 - self.ys) * self.h / torch.tan(p[..., 2:3] * math.pi + 1e-5)
        return p[..., 1:2] + rise / (self.w - 1)

    def forward(self, pyramid):
        batch, along = pyramid[0].shape[0], []
        param = self.prior_embeddings.weight.expand(batch, -1, -1)
        line = self.line(param)
        for stage, features in enumerate(reversed(pyramid)):         # coarse to fine
            # The two round the sampled rows differently, and CLRNet samples downwards.
            x, rows = line[..., self.rows], self.rows / (self.ROWS - 1)
            if self.upwards:
                y = rows.flip(-1)
            else:
                x, y = x.flip(-1), 1 - rows.flip(-1)
            grid = torch.stack([x, y.expand_as(x)], -1) * 2 - 1
            f = F.grid_sample(features, grid, align_corners=True)    # [B, C, lines, samples]
            along.append(f.permute(0, 2, 1, 3).reshape(-1, f.shape[1], self.SAMPLES, 1))
            c = r = self.roi_gather(along, features, stage)
            for layer in self.cls_modules:
                c = layer(c)
            for layer in self.reg_modules:
                r = layer(r)
            score, r = self.cls_layers(c), self.reg_layers(r)
            param = param + r[..., :3]
            line = self.line(param)
        # Score, start (0 bottom .. 1 top), length, and x per row; everything relative to 1.
        start = 1 - param[..., :1] if self.upwards else param[..., :1]
        return torch.cat([score.softmax(-1)[..., 1:], start, r[..., 3:4], line + r[..., 4:]], -1)


class ClrNet(nn.Module):
    """upwards: conventions of CLRerNet (start measured from the top, samples from the bottom)."""

    def __init__(self, backbone='dla34', size=(320, 800), upwards=False):
        super().__init__()
        self.backbone = Dla34() if backbone == 'dla34' else _resnet(backbone)
        self.neck, self.heads = _Pyramid(), _LineHead(size, upwards)

    def forward(self, x):
        """[B, 192, 3 + 72]: score, start, length, x from bottom to top."""
        dla = isinstance(self.backbone, Dla34)
        return self.heads(self.neck(self.backbone(x) if dla
                                    else _resnet_features(self.backbone, x)))


# ------------------------------------------------------------------------ checkpoints
def _state(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('model', 'net', 'state_dict'):
        if key in data:
            data = data[key]
    return {k.removeprefix('module.'): v for k, v in data.items()}


def _fill(model, state):
    """Load what the network needs; extra entries, such as training-only layers, are ignored."""
    missing = model.load_state_dict(state, strict=False).missing_keys
    missing = [k for k in missing if not k.endswith('num_batches_tracked')]
    if missing:
        raise ValueError(f'The checkpoint does not fit the network; missing {missing[:5]}')
    return model.eval()


def load_ultrafast(path):
    """The sizes tell the dataset and the backbone. Returns the network and True for CULane."""
    s = _state(path)
    culane = s['cls.1.weight'].shape[1] == 10 * 50 * 8
    backbone = 'resnet34' if 'model.layer3.5.conv1.weight' in s else 'resnet18'
    kw = {} if culane else dict(size=(320, 800), grid=(100, 100), anchors=(56, 41), norm=False)
    return _fill(UltraFast(backbone, **kw), s), culane


def load_clrnet(path):
    s = _state(path)
    upwards = any(k.startswith('bbox_head.') for k in s)             # names used by CLRerNet
    rename = (('bbox_head.anchor_generator.', 'heads.'), ('bbox_head.attention.attention.',
              'heads.roi_gather.'), ('bbox_head.attention.', 'heads.roi_gather.'),
              ('bbox_head.', 'heads.'), ('backbone.model.', 'backbone.'))
    out = {}
    for k, v in s.items():
        for a, b in rename:
            if k.startswith(a):
                k = b + k[len(a):]
                break
        out[k] = v
    backbone = 'dla34' if 'backbone.level2.tree1.conv1.weight' in out else (
        'resnet34' if 'backbone.layer3.5.conv1.weight' in out else 'resnet18')
    return _fill(ClrNet(backbone, upwards=upwards), out)
