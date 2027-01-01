"""3D object detection from LiDAR, and fusion with camera detections.

detector3d: detect(points[N, 4]) -> list of Box with label and score
fusion:     fuse(boxes, detections2d, calib, image_shape) -> list of Box
"""
import os
from dataclasses import replace

import numpy as np

from .. import rotated
from ..geometry import Box, wrap
from ..registry import register
from .perception import LidarDetector

CLASS_NAMES = ('Car', 'Pedestrian', 'Cyclist')


@register('detector3d', 'cluster')
class Cluster:
    """Ground removal, clustering and box fitting, classified by size alone. No training."""

    def __init__(self, ground_removal='ransac', clustering='euclidean', min_score=0.0):
        if clustering == 'euclidean':
            clustering = {'name': 'euclidean', 'params': {'tolerance': 0.6, 'min_points': 10}}
        self.detector = LidarDetector({'ground_removal': ground_removal,
                                       'clustering': clustering})
        self.min_score = min_score

    def detect(self, points):
        out = []
        for b in self.detector.detect(points[:, :3].astype(float)):
            label, score = self.classify(b)
            if score > self.min_score:
                out.append(replace(b, label=label, score=score))
        return out

    @staticmethod
    def classify(b):
        """Compare the size with typical ones; the score only expresses similarity."""
        typical = {'Car': (4.3, 1.8, 1.5), 'Pedestrian': (0.7, 0.6, 1.7),
                   'Cyclist': (1.7, 0.6, 1.7)}
        size = np.log([b.length, b.width, b.height])
        fit = {k: float(np.exp(-((size - np.log(v)) ** 2).sum() / 0.3))
               for k, v in typical.items()}
        label = max(fit, key=fit.get)
        return label, fit[label]


class PillarDetector:
    """Common part of the learned detectors. The file type of weights selects the runtime: .pth is
    PyTorch, .onnx is ONNX Runtime, .engine is TensorRT (nn/trt.py makes one)."""

    RANGE = np.array([0, -39.68, -3, 69.12, 39.68, 1])
    CELL, NX, NY, MAX_POINTS = 0.16, 432, 496, 32

    def __init__(self, weights, score_threshold=0.1, nms_iou=0.01, device=None):
        path = os.path.expanduser(weights)
        if not os.path.isabs(path):
            path = os.path.join(os.path.expanduser(os.environ.get('MODEL_ROOT', '.')), path)
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path} not found. Set MODEL_ROOT or give a full path; '
                                    'see "AI perception" in the README for the download.')
        load = {'.onnx': self._onnx, '.engine': self._tensorrt}.get(os.path.splitext(path)[1],
                                                                    self._torch)
        self.run = load(path, device)
        self.th, self.nms = score_threshold, nms_iou

    @staticmethod
    def _torch(path, device):
        import torch

        from ..nn.pointpillars import load
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        model = load(path, device)

        def run(pillars, index):
            with torch.inference_mode():
                out = model(torch.from_numpy(pillars).to(device), torch.from_numpy(index).to(device))
            return [o.cpu().numpy() for o in out]
        return run

    @staticmethod
    def _onnx(path, device):
        """device: cpu, cuda or tensorrt (needs a TensorRT installation); default: best of cpu, cuda."""
        import onnxruntime as ort
        names = {'cpu': 'CPUExecutionProvider', 'cuda': 'CUDAExecutionProvider',
                 'tensorrt': 'TensorrtExecutionProvider'}
        if device is None:
            device = 'cuda' if names['cuda'] in ort.get_available_providers() else 'cpu'
        if device != 'cpu' and hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()             # find the CUDA libraries that come with PyTorch
        session = ort.InferenceSession(path, providers=[names[device], names['cpu']])
        if session.get_providers()[0] != names[device]:
            raise RuntimeError(f'ONNX Runtime cannot use {device}; see its log above')
        return lambda pillars, index: session.run(None, {'pillars': pillars, 'index': index})

    @staticmethod
    def _tensorrt(path, device):
        """An engine only works on the kind of GPU and the TensorRT version that built it."""
        from ..nn.trt import Engine
        engine = Engine(path)
        limit = engine.max_shape('pillars')[0]
        return lambda pillars, index: engine.run(pillars=pillars[:limit], index=index[:limit])

    def pillars(self, points):
        """Group points into vertical columns: ([V, 32, 10] features, [V] cell index)."""
        lo, hi = self.RANGE[:3], self.RANGE[3:]
        x, y, h = points[:, 0], points[:, 1], points[:, 2]
        p = points[np.flatnonzero((x >= lo[0]) & (x < hi[0]) & (y >= lo[1]) & (y < hi[1])
                                  & (h >= lo[2]) & (h < hi[2])), :4].astype(np.float32)
        col = np.minimum((np.subtract(p[:, 0], lo[0], dtype=float) / self.CELL).astype(np.int32),
                         self.NX - 1)
        row = np.minimum((np.subtract(p[:, 1], lo[1], dtype=float) / self.CELL).astype(np.int32),
                         self.NY - 1)
        cell = row * self.NX + col
        order = np.argsort(cell, kind='stable')
        cell = cell[order]
        first = np.flatnonzero(np.diff(cell, prepend=-1))             # where each pillar starts
        count = np.diff(first, append=len(cell))
        group = np.repeat(np.arange(len(first)), count)
        rank = np.arange(len(cell)) - first[group]                    # position in the pillar
        keep = rank < self.MAX_POINTS
        p, group, rank, cell = p[order[keep]], group[keep], rank[keep], cell[first].astype(np.int64)
        count = np.minimum(count, self.MAX_POINTS)
        out = np.zeros((len(cell), self.MAX_POINTS, 10), np.float32)
        if not len(cell):
            return out, cell
        total = np.add.reduceat(p[:, :3].astype(float), np.cumsum(count) - count)
        centre = np.stack([(cell % self.NX + 0.5) * self.CELL + lo[0],
                           (cell // self.NX + 0.5) * self.CELL + lo[1],
                           np.full(len(cell), -1.0)], 1)
        feature = np.empty((len(p), 10), np.float32)
        feature[:, :4] = p
        feature[:, 4:7] = p[:, :3] - (total / count[:, None])[group]
        feature[:, 7:] = p[:, :3] - centre[group]
        out.reshape(-1, 10)[group * self.MAX_POINTS + rank] = feature
        return out, cell

    def detect(self, points):
        features, cell = self.pillars(points)
        if len(cell) < 2:
            return []
        box, score, label = self.decode(*self.run(features, cell))
        return [Box(*box[i, :2], wrap(box[i, 6]), box[i, 3], box[i, 4], box[i, 5], z=box[i, 2],
                    label=CLASS_NAMES[label[i]], score=float(score[i]))
                for i in rotated.nms(box[:, [0, 1, 3, 4, 6]], score, self.nms)]


@register('detector3d', 'pointpillars')
class PointPillars(PillarDetector):
    """Anchor-based: refines 6 template boxes per cell (Lang et al., CVPR 2019)."""

    ANCHORS = np.array([[3.9, 1.6, 1.56, -1.0], [0.8, 0.6, 1.73, 0.265], [1.76, 0.6, 1.73, 0.265]])

    def __init__(self, weights='pointpillar_7728.pth', **kw):
        super().__init__(weights, **kw)
        # Anchor centres; the order must match the network output: y, x, class, heading.
        x = np.linspace(self.RANGE[0], self.RANGE[3], self.NX // 2)
        y = np.linspace(self.RANGE[1], self.RANGE[4], self.NY // 2)
        a = np.zeros((len(y), len(x), 3, 2, 7), np.float32)
        a[..., 0], a[..., 1] = x[None, :, None, None], y[:, None, None, None]
        a[..., 2] = self.ANCHORS[None, None, :, None, 3]
        a[..., 3:6] = self.ANCHORS[None, None, :, None, :3]
        a[..., 1, 6] = 1.57
        self.anchors = a.reshape(-1, 7)

    def decode(self, cls, reg, direction):
        best = np.maximum(np.maximum(cls[:, 0], cls[:, 1]), cls[:, 2])     # faster than max(1)
        idx = np.flatnonzero(best > np.log(self.th / (1 - self.th)))      # before the sigmoid
        idx = idx[np.argsort(-best[idx])][:4096]
        a, r = self.anchors[idx], reg[idx]
        diag = np.hypot(a[:, 3], a[:, 4])
        box = np.empty((len(idx), 7))
        box[:, 0], box[:, 1] = r[:, 0] * diag + a[:, 0], r[:, 1] * diag + a[:, 1]
        box[:, 2] = r[:, 2] * a[:, 5] + a[:, 2]
        box[:, 3:6] = np.exp(r[:, 3:6]) * a[:, 3:6]
        # The heading is regressed modulo 180 degrees; a classifier picks front or back.
        yaw = r[:, 6] + a[:, 6] - 0.78539
        yaw = yaw - np.floor(yaw / np.pi) * np.pi + 0.78539
        box[:, 6] = yaw + np.pi * direction[idx].argmax(1)
        score = 1 / (1 + np.exp(-best[idx]))
        label = cls[idx].argmax(1)
        return box, score, label


@register('detector3d', 'centerpoint')
class CenterPoint(PillarDetector):
    """Anchor-free: finds object centres as peaks in a heatmap (Yin et al., CVPR 2021)."""

    def __init__(self, weights='centerpoint_kitti.pth', nms_iou=0.1, **kw):
        super().__init__(weights, nms_iou=nms_iou, **kw)

    def decode(self, heat, reg):
        """heat: [3, H, W], zero except at peaks; reg: [8, H, W]."""
        label, row, col = np.nonzero(heat > self.th)
        score, r = heat[label, row, col], reg[:, row, col].astype(float)
        step = 2 * self.CELL
        box = np.stack([(col + r[0]) * step + self.RANGE[0], (row + r[1]) * step + self.RANGE[1],
                        r[2], *np.exp(np.clip(r[3:6], -3, 3)), np.arctan2(r[6], r[7])], 1)
        return box, score, label


# ------------------------------------------------------------------------ fusion
def _iou2d(a, b):
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(hi - lo, 0), -1)
    area = [np.prod(x[:, 2:] - x[:, :2], 1) for x in (a, b)]
    return inter / np.maximum(area[0][:, None] + area[1][None] - inter, 1e-9)


def match_to_image(boxes, dets, calib, shape, min_iou):
    """Pair 3D boxes with 2D detections by image overlap: {box index: detection index}."""
    from scipy.optimize import linear_sum_assignment

    from ..kitti_object import image_box
    rects = [image_box(b, calib, shape) for b in boxes]
    seen = [i for i, r in enumerate(rects) if r is not None]
    if not seen or not dets:
        return {}
    iou = _iou2d(np.array([rects[i] for i in seen]), np.array([d.box for d in dets]))
    rows, cols = linear_sum_assignment(-iou)
    return {seen[r]: int(c) for r, c in zip(rows, cols) if iou[r, c] > min_iou}


@register('fusion', 'none')
class NoFusion:
    def fuse(self, boxes, dets, calib, shape):
        return boxes


@register('fusion', 'camera_label')
class CameraLabel:
    """The LiDAR says where, the camera says what: keep only boxes the camera confirms."""

    def __init__(self, min_iou=0.3):
        self.min_iou = min_iou

    def fuse(self, boxes, dets, calib, shape):
        dets = [d for d in dets if d.label in CLASS_NAMES]
        pairs = match_to_image(boxes, dets, calib, shape, self.min_iou)
        return [replace(boxes[i], label=dets[j].label, score=dets[j].score)
                for i, j in pairs.items()]


@register('fusion', 'score')
class ScoreFusion:
    """Late fusion of two detectors: agreement raises the score, a miss lowers it."""

    def __init__(self, min_iou=0.4, miss_penalty=0.7):
        self.min_iou, self.penalty = min_iou, miss_penalty

    def fuse(self, boxes, dets, calib, shape):
        out = []
        by_label = {k: [d for d in dets if d.label == k] for k in CLASS_NAMES}
        for label, group in by_label.items():
            mine = [b for b in boxes if b.label == label]
            pairs = match_to_image(mine, group, calib, shape, self.min_iou)
            for i, b in enumerate(mine):
                if i in pairs:             # noisy-OR of two independent opinions
                    s = 1 - (1 - b.score) * (1 - group[pairs[i]].score)
                else:
                    s = b.score * self.penalty
                out.append(replace(b, score=s))
        return out
