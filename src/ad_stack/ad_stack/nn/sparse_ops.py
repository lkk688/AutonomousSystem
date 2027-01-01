"""Plain PyTorch versions of the compiled operations that FSHNet uses."""
import sys
import types
from importlib import import_module

import torch

from .mmcv1 import Unused, package


def scatter_add(x, index, dim=0):
    return x.new_zeros(int(index.max()) + 1, *x.shape[1:]).index_add_(0, index, x)


def scatter_mean(x, index, dim=0):
    count = torch.bincount(index).clamp(min=1).view(-1, *[1] * (x.dim() - 1))
    return scatter_add(x, index) / count


def scatter_max(x, index, dim=0):
    out = x.new_zeros(int(index.max()) + 1, *x.shape[1:])
    where = index.view(-1, *[1] * (x.dim() - 1)).expand_as(x)
    return out.scatter_reduce_(0, where, x, 'amax', include_self=False), None


def matmul_kv(k, v, offsets, counts):
    """k, v [N, heads, d], ordered by window -> one matrix k^T v per window and head."""
    k, v = k.transpose(0, 1), v.transpose(0, 1)
    return torch.stack([k[:, a:a + n].transpose(1, 2) @ v[:, a:a + n]
                        for a, n in zip(offsets.tolist(), counts.tolist())])


def matmul_qc(q, c, offsets, counts):
    """q [N, heads, d] times the matrix of its window."""
    q = q.transpose(0, 1)
    return torch.cat([q[:, a:a + n] @ c[w] for w, (a, n) in enumerate(
        zip(offsets.tolist(), counts.tolist()))], 1).transpose(0, 1)


def nms(boxes, scores, threshold, **unused):
    """Greedy suppression by the overlap of rotated boxes seen from above."""
    from .. import rotated
    keep = rotated.nms(boxes[:, [0, 1, 3, 4, 6]].double().cpu().numpy(), scores.cpu().numpy(),
                       threshold)
    keep = torch.as_tensor(keep, device=scores.device)
    return keep, scores[keep]


class attributes(dict):
    """A config whose entries can also be read as attributes, like EasyDict."""

    def __init__(self, content):
        super().__init__({k: attributes(v) if isinstance(v, dict) else v
                          for k, v in content.items()})

    __getattr__ = dict.__getitem__

    def __deepcopy__(self, memo):
        return attributes(self)

    __setattr__ = dict.__setitem__


def install_fshnet(folder):
    """Import only the parts of the pcdet package that inference needs."""
    def fake(name, **content):
        module = types.ModuleType(name)
        vars(module).update(content)
        sys.modules[name] = module
        parent, _, child = name.rpartition('.')
        if parent in sys.modules:
            setattr(sys.modules[parent], child, module)
        return module
    for name in ('', '.utils', '.ops', '.models', '.models.model_utils', '.models.backbones_3d',
                 '.models.backbones_3d.vfe', '.models.dense_heads',
                 '.models.dense_heads.target_assigner'):
        package('pcdet' + name, folder + name.replace('.', '/'))
    scatter = fake('torch_scatter', scatter_add=scatter_add, scatter_mean=scatter_mean,
                   scatter_max=scatter_max)
    utils = fake('iou3d_nms_utils', nms_gpu=nms)
    fake('pcdet.ops.iou3d_nms', iou3d_nms_utils=utils, iou3d_nms_cuda=None)
    fake('pcdet.ops.roiaware_pool3d', roiaware_pool3d_utils=None)
    names = ('SigmoidFocalClassificationLoss', 'L1Loss', 'GaussianFocalLoss', 'IouLossSparse',
             'IouRegLossSparse', 'focal_loss_sparse')
    fake('pcdet.utils.loss_utils', **{n: Unused for n in names})
    fake('pcdet.models.dense_heads.target_assigner.hungarian_assigner',
         HungarianAssigner3D=lambda **kwargs: None)

    def split_heads(x, pattern, h):
        return x.unflatten(1, (h, -1)) if pattern.startswith('n (h c)') else x.flatten(1)
    fake('pcdet.models.model_utils.scatterformer_utils', rearrange=split_heads,
         scatter_matmul_kv=matmul_kv, scatter_matmul_qc=matmul_qc, torch_scatter=scatter)
    vfe = import_module('pcdet.models.backbones_3d.vfe.dynamic_voxel_vfe')
    backbone = import_module('pcdet.models.backbones_3d.fshnet_nusc')
    head = import_module('pcdet.models.dense_heads.transfusion_head')
    return {'vfe': vfe.DynamicVoxelVFE, 'backbone': backbone.FSHNet_nusc,
            'head': head.TransFusionHead}
