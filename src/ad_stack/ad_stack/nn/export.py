"""Export networks to ONNX. nn/trt.py then builds TensorRT engines, which need no PyTorch.

  python3 -m ad_stack.nn.export clrnet clrernet_culane_dla34_ema.pth clrernet.onnx
  $AD_MMDET3D_PYTHON -m ad_stack.nn.export streampetr stream_petr.pth folder   # needs AD_MMDET3D_ROOT

Needs the package onnx. For PointPillars and CenterPoint use nn/pointpillars.py.
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch import nn


def _write(model, example, path, inputs, outputs):
    with torch.inference_mode():
        torch.onnx.export(model, example, str(path), input_names=inputs, output_names=outputs,
                          opset_version=17, dynamo=False)
    print(f'Wrote {path}')


def clrnet(weights, output):
    from .lane_nets import load_clrnet
    _write(load_clrnet(weights), (torch.rand(1, 3, 320, 800),), output, ['image'], ['lines'])


class _Images(nn.Module):
    """RGB bytes [6, H, W, 3] -> image features."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean)[None, :, None, None])
        self.register_buffer('std', torch.tensor(std)[None, :, None, None])

    def forward(self, images):
        x = images.float().permute(0, 3, 1, 2)[:, [2, 1, 0]]
        return self.model.extract_img_feat(((x - self.mean) / self.std)[None])


class _Inverse:
    """Gives the head a matrix that was inverted outside; ONNX has no operator for it."""

    def __init__(self, inverse):
        self.inverse = lambda: inverse


class _HalfTransformer(nn.Module):
    """16 bit inside the transformer only: the 3D positions before it overflow in 16 bit."""

    def __init__(self, transformer):
        super().__init__()
        self.transformer = transformer.half()

    def forward(self, *inputs):
        out, other = self.transformer(*(x.half() if torch.is_tensor(x) else x for x in inputs))
        return out.float(), other


class _Head(nn.Module):
    """The head for one frame. The memory comes from outside, already moved to the current
    position of the car; StreamPetrEngine in modules/surround.py keeps it."""

    def __init__(self, model, size):
        super().__init__()
        self.model, self.head, self.size = model, model.pts_bbox_head, size
        self.head.transformer = _HalfTransformer(self.head.transformer)
        self.head.pre_update_memory = lambda data: None
        self.head.post_update_memory = self._keep

    def _keep(self, data, pose, scores, boxes, embedding, mask):
        self.embedding = embedding[-1]

    def forward(self, features, intrinsics, image_to_lidar, embedding, points, age, motion,
                velocity):
        h = self.head
        h.memory_embedding, h.memory_reference_point, h.memory_timestamp = embedding, points, age
        h.memory_egopose, h.memory_velo = motion, velocity
        where = self.model.prepare_location(features, *self.size)
        out = h(where, [{'pad_shape': [(*self.size, 3)]}], None, img_feats=features,
                intrinsics=intrinsics, lidar2img=_Inverse(image_to_lidar))
        return out['all_cls_scores'][-1].sigmoid(), out['all_bbox_preds'][-1], self.embedding


def streampetr(weights, folder):
    weights, folder = os.path.abspath(weights), os.path.abspath(folder)
    root = os.environ['AD_MMDET3D_ROOT']
    os.makedirs(folder, exist_ok=True)
    os.chdir(root)
    sys.path.insert(0, root)
    from mmengine.registry import init_default_scope
    init_default_scope('mmdet3d')
    import projects.PETR.petr  # noqa: F401
    from projects.StreamPETR.streampetr import StreamPETRInference
    from projects.StreamPETR.streampetr.config_parts import FINAL_DIM, IMG_NORM
    model = StreamPETRInference()
    model.load_checkpoint(weights)
    model.eval()
    head = model.pts_bbox_head
    torch.nan_to_num = lambda x: x                         # only a guard for 16-bit training
    images = torch.randint(0, 255, (6, *FINAL_DIM, 3), dtype=torch.uint8)
    net = _Images(model, IMG_NORM['mean'], IMG_NORM['std'])
    _write(net, (images,), f'{folder}/images.onnx', ['images'], ['features'])
    with torch.inference_mode():
        features, n = net(images), head.memory_len
        start = head.pseudo_reference_points.weight * (head.pc_range[3:6] - head.pc_range[:3])
        np.save(f'{folder}/start.npy', (start + head.pc_range[:3]).numpy())
    eye = torch.eye(4)
    _write(_Head(model, FINAL_DIM),
           (features, eye.repeat(1, 6, 1, 1) * 600, eye.repeat(1, 6, 1, 1),
            torch.rand(1, n, head.embed_dims), torch.rand(1, n, 3), torch.rand(1, n, 1),
            eye.repeat(1, n, 1, 1), torch.rand(1, n, 2)), f'{folder}/head.onnx',
           ['features', 'intrinsics', 'image_to_lidar', 'embedding', 'points', 'age', 'motion',
            'velocity'], ['scores', 'boxes', 'new_embedding'])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('network', choices=['clrnet', 'streampetr'])
    ap.add_argument('weights')
    ap.add_argument('output', help='ONNX file, or for streampetr a folder')
    args = ap.parse_args()
    globals()[args.network](args.weights, args.output)


if __name__ == '__main__':
    main()
