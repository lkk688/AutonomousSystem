"""PointPillars (Lang et al., CVPR 2019) in plain PyTorch, without custom CUDA operators.

Layer names match OpenPCDet, so its KITTI checkpoint loads directly. Export to ONNX with:

  python3 -m ad_stack.nn.pointpillars pointpillar_7728.pth pointpillars.onnx
"""
import argparse

import torch
from torch import nn


def _conv_bn(cin, cout, stride=1):
    pad = [nn.ZeroPad2d(1)] if stride > 1 else []
    return pad + [nn.Conv2d(cin, cout, 3, stride, 0 if stride > 1 else 1, bias=False),
                  nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01), nn.ReLU()]


class PillarFeatures(nn.Module):
    """A tiny PointNet: turns the points of each pillar into one 64-value feature."""

    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.linear = nn.Linear(10, 64, bias=False)
        layer.norm = nn.BatchNorm1d(64, eps=1e-3, momentum=0.01)
        self.pfn_layers = nn.ModuleList([layer])

    def forward(self, pillars):                            # [V, 32, 10]
        layer = self.pfn_layers[0]
        x = layer.norm(layer.linear(pillars).transpose(1, 2)).relu()
        return x.max(2).values                             # [V, 64]


class Backbone(nn.Module):
    """Convolutions at three scales, upsampled to one resolution and concatenated."""

    def __init__(self):
        super().__init__()
        self.blocks, self.deblocks = nn.ModuleList(), nn.ModuleList()
        cin = 64
        for depth, cout, up in ((3, 64, 1), (5, 128, 2), (5, 256, 4)):
            layers = _conv_bn(cin, cout, 2)
            for _ in range(depth):
                layers += _conv_bn(cout, cout)
            self.blocks.append(nn.Sequential(*layers))
            self.deblocks.append(nn.Sequential(
                nn.ConvTranspose2d(cout, 128, up, up, bias=False),
                nn.BatchNorm2d(128, eps=1e-3, momentum=0.01), nn.ReLU()))
            cin = cout

    def forward(self, x):
        out = []
        for block, up in zip(self.blocks, self.deblocks):
            x = block(x)
            out.append(up(x))
        return torch.cat(out, 1)


class PillarNetwork(nn.Module):
    """Point cloud -> bird's-eye-view features at half the pillar resolution."""

    def __init__(self, grid=(432, 496)):
        super().__init__()
        self.nx, self.ny = grid
        self.vfe, self.backbone_2d = PillarFeatures(), Backbone()

    def features(self, pillars, index, batch=1):
        """pillars: [V, 32, 10]; index: [V] cell number (frame * ny + y) * nx + x."""
        feat = self.vfe(pillars)
        bev = torch.zeros(batch * self.nx * self.ny, 64, dtype=feat.dtype, device=feat.device)
        bev = bev.index_put((index,), feat)
        return self.backbone_2d(bev.reshape(batch, self.ny, self.nx, 64).permute(0, 3, 1, 2))


class PointPillars(PillarNetwork):
    """Outputs raw predictions for 6 anchors (3 classes x 2 headings) per BEV cell."""

    outputs = ('cls', 'box', 'dir')

    def __init__(self):
        super().__init__()
        self.dense_head = nn.Module()
        self.dense_head.conv_cls = nn.Conv2d(384, 18, 1)
        self.dense_head.conv_box = nn.Conv2d(384, 42, 1)
        self.dense_head.conv_dir_cls = nn.Conv2d(384, 12, 1)

    def forward(self, pillars, index):
        x = self.features(pillars, index)
        head = self.dense_head
        return (head.conv_cls(x).permute(0, 2, 3, 1).reshape(-1, 3),
                head.conv_box(x).permute(0, 2, 3, 1).reshape(-1, 7),
                head.conv_dir_cls(x).permute(0, 2, 3, 1).reshape(-1, 2))


def load(path, device='cpu'):
    """Load a PointPillars or CenterPoint checkpoint; the layer names tell which one it is."""
    from .centerpoint import CenterPoint
    state = torch.load(path, map_location='cpu', weights_only=True)['model_state']
    state.pop('global_step', None)
    model = PointPillars() if 'dense_head.conv_cls.weight' in state else CenterPoint()
    model.load_state_dict(state)
    return model.eval().to(device)


def export(checkpoint, output):
    example = (torch.zeros(100, 32, 10), torch.arange(100))
    model = load(checkpoint)
    torch.onnx.export(model, example, str(output), opset_version=17,
                      input_names=['pillars', 'index'], output_names=list(model.outputs),
                      dynamic_axes={'pillars': {0: 'V'}, 'index': {0: 'V'}}, dynamo=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('checkpoint')
    ap.add_argument('output')
    args = ap.parse_args()
    export(args.checkpoint, args.output)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
