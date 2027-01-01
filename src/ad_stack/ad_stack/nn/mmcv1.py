"""Run models written for MMCV 1.x with plain PyTorch.

Many published models need MMCV 1.x, which has no build for current PyTorch versions and GPUs.
For inference they use only a small part of it: registries that create layers from a config, and
a few simple layers. install() provides that part under the names `mmcv` and `mmdet`, so the
original model code runs unchanged. Losses and training targets are accepted but do nothing.

Parameter names are the same as in the original libraries, so published weights fit.
"""
import inspect
import sys
import types

import torch
from torch import nn


class Registry:
    def __init__(self, name):
        self.name, self.types = name, {}

    def register_module(self, name=None, force=False, module=None):
        def add(cls):
            self.types[name or cls.__name__] = cls
            return cls
        return add(module) if module is not None else add

    def build(self, cfg, default_args=None):
        return build_from_cfg(cfg, self, default_args)


def build_from_cfg(cfg, registry, default_args=None):
    args = {**(default_args or {}), **cfg}
    kind = args.pop('type')
    if isinstance(kind, str):
        if kind not in registry.types:
            raise KeyError(f'{kind} is not registered in {registry.name}')
        kind = registry.types[kind]
    return kind(**args)


class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()
        self.init_cfg = init_cfg

    def init_weights(self):
        pass                                               # weights come from a checkpoint


class Sequential(BaseModule, nn.Sequential):
    def __init__(self, *args, init_cfg=None):
        nn.Sequential.__init__(self, *args)
        self.init_cfg = init_cfg


class Scale(nn.Module):
    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float))

    def forward(self, x):
        return x * self.scale


class Unused(nn.Module):
    """Stands for losses and other parts that only training needs."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, *args, **kwargs):
        raise NotImplementedError('This part exists only for training')


def _identity_decorator(*args, **kwargs):
    if len(args) == 1 and inspect.isfunction(args[0]) and not kwargs:
        return args[0]
    return lambda f: f


def build_activation_layer(cfg):
    return build_from_cfg(cfg, ACTIVATION)


def build_norm_layer(cfg, features, postfix=''):
    args = {k: v for k, v in cfg.items() if k not in ('type', 'requires_grad')}
    kind = {'LN': nn.LayerNorm, 'BN': nn.BatchNorm2d, 'BN1d': nn.BatchNorm1d}[cfg['type']]
    return f'{cfg["type"].lower()}{postfix}', kind(features, **args)


class MultiheadAttention(BaseModule):
    """Attention with a residual connection; position codes are added to query and key."""

    def __init__(self, embed_dims, num_heads, attn_drop=0.0, proj_drop=0.0, dropout_layer=None,
                 init_cfg=None, batch_first=False, dropout=None, **kwargs):
        super().__init__(init_cfg)
        self.embed_dims, self.num_heads, self.batch_first = embed_dims, num_heads, batch_first
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout or attn_drop,
                                          batch_first=batch_first, **kwargs)

    def forward(self, query, key=None, value=None, identity=None, query_pos=None, key_pos=None,
                attn_mask=None, key_padding_mask=None, **kwargs):
        key = query if key is None else key
        value = key if value is None else value
        identity = query if identity is None else identity
        if key_pos is None and query_pos is not None and query_pos.shape == key.shape:
            key_pos = query_pos
        query = query if query_pos is None else query + query_pos
        key = key if key_pos is None else key + key_pos
        return identity + self.attn(query, key, value, attn_mask=attn_mask,
                                    key_padding_mask=key_padding_mask, need_weights=False)[0]


class FlashAttention(MultiheadAttention):
    """Replaces the flash-attn package, with the behaviour that the published weights were trained
    with: its mask is True for the keys that are *used*, the opposite of PyTorch, and a query
    without any key gets zeros.
    """

    def __init__(self, *args, **kwargs):
        kwargs['batch_first'] = True
        super().__init__(*args, **kwargs)

    def forward(self, query, key=None, value=None, identity=None, query_pos=None, key_pos=None,
                key_padding_mask=None, **kwargs):
        key = query if key is None else key
        value = key if value is None else value
        identity = query if identity is None else identity
        if key_pos is None and query_pos is not None and query_pos.shape == key.shape:
            key_pos = query_pos
        query = query if query_pos is None else query + query_pos
        key = key if key_pos is None else key + key_pos
        W, B = self.attn.in_proj_weight.chunk(3), self.attn.in_proj_bias.chunk(3)
        q, k, v = (nn.functional.linear(x, w, b).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
                   for x, w, b in zip((query, key, value), W, B))
        used = None
        if key_padding_mask is not None:
            used = key_padding_mask[:, None, None]
        out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=used)
        if used is not None:
            out = out.masked_fill(~used.any(-1, keepdim=True), 0)
        return identity + self.attn.out_proj(out.transpose(1, 2).flatten(2))


class ResNet(nn.Module):
    """ResNet that returns the features of its four stages. Parameter names match mmdet."""

    def __init__(self, depth=50, out_indices=(0, 1, 2, 3), **kwargs):
        super().__init__()
        import torchvision
        net = getattr(torchvision.models, f'resnet{depth}')(weights=None)
        for name in ('conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4'):
            self.add_module(name, getattr(net, name))
        self.out_indices = out_indices

    def forward(self, x):
        x, out = self.maxpool(self.relu(self.bn1(self.conv1(x)))), []
        for k in range(4):
            x = getattr(self, f'layer{k + 1}')(x)
            if k in self.out_indices:
                out.append(x)
        return tuple(out)


class _Conv(nn.Module):
    def __init__(self, a, b, k):
        super().__init__()
        self.conv = nn.Conv2d(a, b, k, padding=k // 2)

    def forward(self, x):
        return self.conv(x)


class FPN(nn.Module):
    """Feature pyramid without extra levels."""

    def __init__(self, in_channels, out_channels, num_outs, start_level=0, **kwargs):
        super().__init__()
        if start_level or num_outs != len(in_channels):
            raise NotImplementedError('Only a pyramid with one output per input is supported')
        self.lateral_convs = nn.ModuleList(_Conv(c, out_channels, 1) for c in in_channels)
        self.fpn_convs = nn.ModuleList(_Conv(out_channels, out_channels, 3) for _ in in_channels)

    def forward(self, inputs):
        x = [conv(f) for conv, f in zip(self.lateral_convs, inputs)]
        for k in range(len(x) - 1, 0, -1):
            x[k - 1] = x[k - 1] + nn.functional.interpolate(x[k], size=x[k - 1].shape[2:])
        return tuple(conv(f) for conv, f in zip(self.fpn_convs, x))


ACTIVATION, NORM = Registry('activation'), Registry('norm')
ATTENTION, FFN_LAYERS = Registry('attention'), Registry('feedforward network')
PLUGIN, POSITION = Registry('plugin'), Registry('positional encoding')
MODELS = Registry('models')                                # mmdet 2.x also has one for all of these
CODERS, SAMPLERS, ASSIGNERS = Registry('coder'), Registry('sampler'), Registry('assigner')
COSTS = Registry('match cost')

ACTIVATION.types.update(ReLU=nn.ReLU, GELU=nn.GELU, SiLU=nn.SiLU)
NORM.types['LN'] = nn.LayerNorm
ATTENTION.types.update(MultiheadAttention=MultiheadAttention)
MODELS.types.update(ResNet=ResNet, FPN=FPN, **{k: Unused for k in (
    'FocalLoss', 'L1Loss', 'CrossEntropyLoss', 'GaussianFocalLoss')})


def _names():
    skip, nothing = _identity_decorator, (lambda *a, **k: None)
    unused = Unused
    cnn = {'Linear': nn.Linear, 'Scale': Scale, 'build_activation_layer': build_activation_layer,
           'build_norm_layer': build_norm_layer, 'bias_init_with_prob': lambda p: 0.0,
           'xavier_init': nothing, 'constant_init': nothing}
    runner = {'BaseModule': BaseModule, 'Sequential': Sequential, 'auto_fp16': skip,
              'force_fp32': skip}
    boxes = {'BBOX_CODERS': CODERS, 'BBOX_SAMPLERS': SAMPLERS, 'BBOX_ASSIGNERS': ASSIGNERS}
    build = {f'build_{k}': MODELS.build for k in ('backbone', 'neck', 'head', 'loss')}
    models = {'BaseDetector': BaseModule, 'DETECTORS': MODELS, 'HEADS': MODELS, 'LOSSES': MODELS,
              **build}
    layers = {'ATTENTION': ATTENTION, 'PLUGIN_LAYERS': PLUGIN, 'POSITIONAL_ENCODING': POSITION,
              'FEEDFORWARD_NETWORK': FFN_LAYERS, 'NORM_LAYERS': NORM}
    return {
        'mmcv.utils': {'build_from_cfg': build_from_cfg, 'deprecated_api_warning': skip},
        'mmcv.cnn': cnn, 'mmcv.cnn.bricks.registry': layers,
        'mmcv.cnn.bricks.drop': {'build_dropout': lambda cfg: nn.Identity()},
        'mmcv.cnn.bricks.transformer': {'FFN': Unused},
        'mmcv.runner': runner, 'mmcv.runner.base_module': runner,
        'mmdet.core': {'reduce_mean': nothing, 'build_assigner': unused,
                       'build_sampler': SAMPLERS.build},
        'mmdet.core.bbox.builder': boxes,
        'mmdet.core.bbox.assigners': {'AssignResult': object, 'BaseAssigner': object},
        'mmdet.core.bbox.match_costs': {'build_match_cost': unused},
        'mmdet.core.bbox.match_costs.builder': {'MATCH_COST': COSTS},
        'mmdet.models': models, 'mmdet.models.builder': models,
        'mmdet.models.losses': {'l1_loss': nothing, 'smooth_l1_loss': nothing},
    }


def install():
    """Provide `mmcv` and `mmdet`. Call it in a process that does not use the real ones."""
    for name in ('mmcv', 'mmdet'):
        if name in sys.modules and not getattr(sys.modules[name], 'ad_stack', False):
            raise RuntimeError(f'The real {name} is already loaded; run this model in its own '
                               f'process with a `python` entry in the config')
    for path, content in _names().items():
        parts = path.split('.')
        for k in range(1, len(parts) + 1):
            name = '.'.join(parts[:k])
            if name not in sys.modules:
                module = types.ModuleType(name)
                module.__path__, module.ad_stack = [], True
                sys.modules[name] = module
                if k > 1:
                    setattr(sys.modules['.'.join(parts[:k - 1])], parts[k - 1], module)
        vars(sys.modules[path]).update(content)


def package(name, folder):
    """Make a folder importable without running its __init__.py, which would load training code."""
    module = types.ModuleType(name)
    module.__path__ = [folder]
    sys.modules[name] = module
    return module


def deformable_aggregation(features, shapes, starts, points, weights):
    """Sample image features at projected 3D points and add them up; replaces a CUDA extension.

    features [B, cameras * pixels, C] or [B, cameras, pixels, C], all scales one after the other
    shapes, starts  [cameras, scales, 2] and [cameras, scales]; the same for all cameras
    points   [B, N, P, cameras, 2]  position in the image, 0..1
    weights  [B, N, P, cameras, scales, groups]
    returns  [B, N, C]
    """
    B, N, P, cams, scales, groups = weights.shape
    features = features.reshape(B * cams, -1, features.shape[-1])
    C, sizes = features.shape[-1], shapes[0].tolist()
    points = points.permute(0, 3, 1, 2, 4).reshape(B * cams, N * P, 2)
    # Most points are visible in one or two of the cameras, so only those pairs are computed.
    # Like the original, a point just outside an image counts nothing, not even a little.
    seen = ((points > 0) & (points < 1)).all(-1)
    count = max(int(seen.sum(1).max()), 1)
    index = seen.byte().argsort(dim=1, descending=True, stable=True)[:, :count]
    grid = points.gather(1, index[..., None].expand(-1, -1, 2)) * 2 - 1
    w = weights.permute(0, 3, 1, 2, 4, 5).reshape(B * cams, N * P, scales * groups)
    w = w.gather(1, index[..., None].expand(-1, -1, scales * groups))
    w = w * seen.gather(1, index)[..., None]               # some rows are padded with unseen points
    w = w.transpose(1, 2).reshape(B * cams, scales, groups, 1, count).to(features.dtype)
    total, start = 0, 0
    for s, (H, W) in enumerate(sizes):
        level = features[:, start:start + H * W].transpose(1, 2).reshape(B * cams, C, H, W)
        start += H * W
        x = nn.functional.grid_sample(level, grid[:, None].to(level.dtype), align_corners=False)
        total = total + x.view(B * cams, groups, C // groups, count) * w[:, s]
    batch = torch.arange(B, device=index.device).repeat_interleave(cams)[:, None]
    owner = (batch * N + index // P).reshape(-1)           # the object that each point belongs to
    out = points.new_zeros(B * N, C)
    out.index_add_(0, owner, total.reshape(B * cams, C, count).transpose(1, 2).reshape(-1, C).float())
    return out.view(B, N, C)
