"""MapTRv2 (Liao et al., IJCV 2024) in plain PyTorch: six cameras -> road lines as point lists.

A depth distribution lifts every image feature into a bird's-eye view. A decoder with 50 lines of
20 points each then reads that view; lines look at each other, then the points of a line do.
Layer names match the authors' checkpoint, so that it loads directly.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .bev_ops import bev_pool

LOW, HIGH = (-15.0, -30.0, -10.0), (15.0, 30.0, 10.0)      # LiDAR frame: x right, y forward
C, LINES, POINTS, STRIDE = 256, 50, 20, 32


def _conv(cin, cout, k, stride=1, **kw):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, **kw), nn.BatchNorm2d(cout),
                         nn.ReLU())


class _Mlp(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(cin, C), nn.Linear(C, C)

    def forward(self, x):
        return self.fc2(self.fc1(x).relu())[..., None, None]


class _Gate(nn.Module):
    """Weights the channels according to the camera's calibration."""

    def __init__(self):
        super().__init__()
        self.conv_reduce, self.conv_expand = nn.Conv2d(C, C, 1), nn.Conv2d(C, C, 1)

    def forward(self, x, camera):
        return x * self.conv_expand(self.conv_reduce(camera).relu()).sigmoid()


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(C, C, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(C, C, 3, padding=1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(C), nn.BatchNorm2d(C)

    def forward(self, x):
        return (x + self.bn2(self.conv2(self.bn1(self.conv1(x)).relu()))).relu()


class _Dilated(nn.Module):
    def __init__(self, kernel, dilation, mid):
        super().__init__()
        self.atrous_conv = nn.Conv2d(C, mid, kernel, padding=dilation * (kernel // 2),
                                     dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(mid)

    def forward(self, x):
        return self.bn(self.atrous_conv(x)).relu()


class _Context(nn.Module):
    """Neighbourhoods of four sizes and the whole image (atrous spatial pyramid pooling)."""

    def __init__(self, mid=96):
        super().__init__()
        self.aspp1, self.aspp2 = _Dilated(1, 1, mid), _Dilated(3, 6, mid)
        self.aspp3, self.aspp4 = _Dilated(3, 12, mid), _Dilated(3, 18, mid)
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), *_conv(C, mid, 1, bias=False))
        self.conv1, self.bn1 = nn.Conv2d(5 * mid, C, 1, bias=False), nn.BatchNorm2d(C)

    def forward(self, x):
        parts = [f(x) for f in (self.aspp1, self.aspp2, self.aspp3, self.aspp4)]
        whole = self.global_avg_pool(x).expand(-1, -1, *x.shape[2:])
        return self.bn1(self.conv1(torch.cat([*parts, whole], 1))).relu()


class _DepthNet(nn.Module):
    def __init__(self, depths):
        super().__init__()
        self.reduce_conv = _conv(C, C, 3)
        self.bn = nn.BatchNorm1d(22)
        self.context_mlp, self.context_se, self.context_conv = _Mlp(22), _Gate(), nn.Conv2d(C, C, 1)
        self.depth_mlp, self.depth_se = _Mlp(22), _Gate()
        self.depth_conv = nn.Sequential(_Block(), _Block(), _Block(), _Context(),
                                        nn.Conv2d(C, depths, 1))

    def forward(self, x, camera):
        camera, x = self.bn(camera), self.reduce_conv(x)
        depth = self.depth_conv(self.depth_se(x, self.depth_mlp(camera)))
        return depth.softmax(1), self.context_conv(self.context_se(x, self.context_mlp(camera)))


class _Encoder(nn.Module):
    """Images -> bird's-eye view of 100 x 200 cells of 0.3 m."""

    CELL = (0.15, 0.15, 20.0)

    def __init__(self):
        super().__init__()
        self.register_buffer('depths', torch.arange(1.0, 35.0, 0.5), persistent=False)
        self.depth_net = _DepthNet(len(self.depths))
        self.downsample = nn.Sequential(*_conv(C, C, 3, bias=False), *_conv(C, C, 3, 2, bias=False),
                                        *_conv(C, C, 3, bias=False))

    def forward(self, x, K, cam_to_ego, cam_to_lidar, scale):
        """x [6, C, h, w]; K [6, 3, 3] of the original images; scale: network / original size."""
        n, _, h, w = x.shape
        zero, s = K.new_zeros(n), K.new_full((n,), scale)
        camera = torch.cat([torch.stack([K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2],
                                         s, zero, zero, zero, s, zero], 1),
                            cam_to_ego[:, :3].reshape(n, 12)], 1)
        depth, context = self.depth_net(x, camera)
        # A 3D point for every feature and depth.
        u = torch.linspace(0, w * STRIDE - 1, w, device=x.device) / scale
        v = torch.linspace(0, h * STRIDE - 1, h, device=x.device) / scale
        d = self.depths[:, None, None].expand(-1, h, w)
        pixel = torch.stack([u.expand(h, w) * d, v[:, None].expand(h, w) * d, d], -1)
        T = cam_to_lidar[:, :3, :3] @ torch.linalg.inv(K)
        points = torch.einsum('nij,dhwj->ndhwi', T, pixel) + cam_to_lidar[:, None, None, None, :3, 3]
        lifted = (depth[:, None] * context[:, :, None]).permute(0, 2, 3, 4, 1)
        low, size = x.new_tensor(LOW), x.new_tensor(self.CELL)
        bev = bev_pool(points[None], lifted[None], low, size, (200, 400, 1))
        return self.downsample(bev.transpose(2, 3))        # [1, C, y, x]


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(C, 8, batch_first=True)

    def forward(self, x, where):
        q = x + where
        return x + self.attn(q, q, x, need_weights=False)[0]


class _Sampling(nn.Module):
    """Deformable attention: each point reads the view at 4 learned places per head."""

    def __init__(self, heads=8, places=4):
        super().__init__()
        self.shape = (heads, places)
        self.sampling_offsets = nn.Linear(C, heads * places * 2)
        self.attention_weights = nn.Linear(C, heads * places)
        self.value_proj, self.output_proj = nn.Linear(C, C), nn.Linear(C, C)

    def forward(self, x, where, reference, bev):
        """x [N, C]; reference [N, 2] in 0..1; bev [C, H, W]"""
        (heads, places), n, (_, H, W) = self.shape, len(x), bev.shape
        q = x + where
        value = self.value_proj(bev.flatten(1).T).T.reshape(heads, C // heads, H, W)
        offset = self.sampling_offsets(q).reshape(n, heads, places, 2) / q.new_tensor([W, H])
        weight = self.attention_weights(q).reshape(n, heads, places).softmax(-1)
        grid = (reference[:, None, None] + offset).transpose(0, 1) * 2 - 1
        got = F.grid_sample(value, grid, align_corners=False)        # [heads, C / heads, N, places]
        out = (got * weight.transpose(0, 1)[:, None]).sum(-1)
        return x + self.output_proj(out.permute(2, 0, 1).reshape(n, C))


class _FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(C, 512), nn.ReLU()), nn.Linear(512, C))

    def forward(self, x):
        return x + self.layers(x)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attentions = nn.ModuleList([_Attention(), _Attention(), _Sampling()])
        self.ffns = nn.ModuleList([_FeedForward()])
        self.norms = nn.ModuleList(nn.LayerNorm(C) for _ in range(4))

    def forward(self, x, where, reference, bev):
        """x and where: [lines, points, C]"""
        # First between lines, one point position at a time; then between the points of a line.
        x = self.norms[0](self.attentions[0](x.transpose(0, 1), where.transpose(0, 1)))
        x = self.norms[1](self.attentions[1](x.transpose(0, 1), where))
        flat = self.attentions[2](x.flatten(0, 1), where.flatten(0, 1), reference, bev)
        return self.norms[3](self.ffns[0](self.norms[2](flat))).view_as(x)


class _Transformer(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.encoder = _Encoder()
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(_Layer() for _ in range(layers))
        self.reference_points = nn.Linear(C, 2)


class _Head(nn.Module):
    def __init__(self, classes=3, layers=6):
        super().__init__()

        def branch(out, norm):
            parts = []
            for _ in range(2):
                parts += [nn.Linear(C, C), *([nn.LayerNorm(C)] if norm else []), nn.ReLU()]
            return nn.Sequential(*parts, nn.Linear(C, out))
        self.transformer = _Transformer(layers)
        self.cls_branches = nn.ModuleList(branch(classes, True) for _ in range(layers))
        self.reg_branches = nn.ModuleList(branch(2, False) for _ in range(layers))
        self.instance_embedding = nn.Embedding(350, 2 * C)           # training uses 300 more
        self.pts_embedding = nn.Embedding(POINTS, 2 * C)

    def forward(self, features, *cameras):
        bev = self.transformer.encoder(features, *cameras)[0]
        query = self.instance_embedding.weight[:LINES, None] + self.pts_embedding.weight
        where, x = query.split(C, -1)
        reference = self.transformer.reference_points(where).flatten(0, 1)      # before sigmoid
        for layer, move in zip(self.transformer.decoder.layers, self.reg_branches):
            x = layer(x, where, reference.sigmoid(), bev)
            reference = reference + move(x.flatten(0, 1))
        return self.cls_branches[-1](x.mean(1)).sigmoid(), reference.sigmoid().view(LINES, POINTS, 2)


class MapTRv2(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        self.img_backbone = torchvision.models.resnet50(weights=None)
        del self.img_backbone.fc
        self.img_neck = nn.Module()
        for name, conv in (('lateral_convs', nn.Conv2d(2048, C, 1)),
                           ('fpn_convs', nn.Conv2d(C, C, 3, padding=1))):
            holder = nn.Module()
            holder.conv = conv
            setattr(self.img_neck, name, nn.ModuleList([holder]))
        self.pts_bbox_head = _Head()

    def forward(self, images, *cameras):
        """images [6, 3, 480, 800], normalised. Returns scores [50, 3] and points [50, 20, 2]."""
        b = self.img_backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(images))))
        x = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        x = self.img_neck.fpn_convs[0].conv(self.img_neck.lateral_convs[0].conv(x))
        with torch.autocast('cuda', enabled=False):        # half precision is for the image part only
            scores, points = self.pts_bbox_head(x.float(), *cameras)
        low, high = points.new_tensor(LOW[:2]), points.new_tensor(HIGH[:2])
        return scores, points * (high - low) + low


def load(state, device='cpu'):
    model = MapTRv2()
    missing = model.load_state_dict(state, strict=False).missing_keys
    if missing:
        raise ValueError(f'The checkpoint does not fit MapTRv2; missing {missing[:5]}')
    return model.eval().to(device)
