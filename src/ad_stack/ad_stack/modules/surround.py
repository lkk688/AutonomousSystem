"""Large pre-trained models that see all around the vehicle.

surround_model: run(frame) -> dict

frame (made by nuscenes_data.NuScenesFrames, or from live sensors):
  points         [N, 5]  x, y, z, intensity 0..255, age in seconds; LiDAR frame
  sweep_sizes    points per sweep; the current one comes first, then up to ten older ones
  images         [6, H, W, 3]  RGB, in the order of CAMERAS
  jpeg, jpeg_sizes   instead of images: six JPEG files one after the other, and their sizes
  gpu_images     instead of images: six RGB tensors [3, H, W] that are already on the GPU
  intrinsics     [6, 3, 3]
  cam_to_lidar   [6, 4, 4]  includes the vehicle motion between the two exposures
  cam_to_ego, lidar_to_ego, ego_to_global   calibration and pose
  time, cam_time, scene
  command        'left', 'right' or 'straight', for models that plan a path

result, depending on the model:
  boxes [M, 9]  x, y, z (centre), length, width, height, yaw, vx, vy in the LiDAR frame,
                with labels [M] (index into CLASSES) and scores [M]
  occupancy [200, 200, 16]  class per 0.4 m voxel in the vehicle frame, 17 = free
  trajectory [T, 2]  future positions, x forward and y left
  futures [M, 12, 2]  most likely path of each box, every 0.5 s, in the LiDAR frame
  map_lines [K, 20, 2]  road lines in the LiDAR frame, with map_labels [K] (index into MAP_CLASSES)
                        and map_scores [K]
  lane_points [N, 2], lane_sizes   lane lines ahead in the LiDAR frame, one after the other

The models themselves are not part of this package: they are imported from checkouts whose paths
are given in the config.
"""
import os
import sys
from importlib import import_module

import numpy as np

from .. import se3
from ..registry import register

CLASSES = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle',
           'bicycle', 'pedestrian', 'traffic_cone')
MAP_CLASSES = ('crossing', 'divider', 'boundary')
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_LEFT',
           'CAM_BACK_RIGHT')


def _enter(root):
    """Make a source checkout importable and resolve its relative paths."""
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f'{root} does not exist')
    os.chdir(root)
    sys.path.insert(0, root)


def _load_mmengine(path):
    from mmengine.logging.history_buffer import HistoryBuffer
    return _load_numpy(path, [HistoryBuffer])


def _load_numpy(path, others=()):
    """Load a checkpoint that also contains training logs, still without running its code."""
    import torch
    # NumPy 2 moved these two functions; checkpoints name the old location.
    core = import_module('numpy._core.multiarray' if np.__version__[0] != '1'
                         else 'numpy.core.multiarray')
    allowed = [*others, np.ndarray, np.dtype, *{type(np.dtype(t)) for t in 'fdilqLQ?'},
               *((getattr(core, f), f'numpy.core.multiarray.{f}') for f in ('_reconstruct', 'scalar'))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location='cpu', weights_only=True)


def _images(frame):
    """The six images as RGB arrays, also when the frame holds JPEG files."""
    if 'images' in frame:
        return frame['images']
    if 'gpu_images' in frame:
        return np.stack([x.permute(1, 2, 0).cpu().numpy() for x in frame['gpu_images']])
    import io
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    def decode(part):
        return np.asarray(Image.open(io.BytesIO(part.tobytes())).convert('RGB'))
    parts = np.split(frame['jpeg'], np.cumsum(frame['jpeg_sizes'])[:-1])
    with ThreadPoolExecutor(len(parts)) as pool:           # Pillow decodes outside Python's lock
        return np.stack(list(pool.map(decode, parts)))


def _recalled(past, now, interval):
    """Models with memory were trained on frames `interval` seconds apart and rely on it. From
    past = [(time, state), ...], drop what is too old and find the state closest to that age.
    Returns the shorter list and the state, or None at the start."""
    past = [p for p in past if 0 < now - p[0] < 4 * interval]
    old = [p for p in past if now - p[0] > 0.7 * interval]
    return past, min(old, key=lambda p: abs(now - p[0] - interval))[1] if old else None


def _reorder(names):
    """Map a model's own class order to CLASSES."""
    return np.array([CLASSES.index(n) for n in names])


@register('surround_model', 'mmdet3d')
class Mmdet3d:
    """Any MMDetection3D 1.x detector for LiDAR, or LiDAR and cameras, such as BEVFusion.

    fast: replace slow steps of BEVFusion by faster ones with the same results.
    half: run the image backbone in 16-bit floating point; results change slightly.
    gpu_images: decode and scale the images on the GPU instead of the CPU; pixels differ slightly.
    """

    LOADERS = ('LoadPointsFromFile', 'LoadPointsFromMultiSweeps', 'LoadMultiViewImageFromFiles',
               'BEVLoadMultiViewImageFromFiles', 'LoadAnnotations3D')

    def __init__(self, root, config, checkpoint, device='cuda', fast=True, half=False,
                 gpu_images=False):
        _enter(root)
        import torch
        from mmengine.config import Config
        from mmengine.dataset import Compose, pseudo_collate
        from mmengine.registry import init_default_scope
        from mmdet3d.registry import MODELS
        from mmdet3d.structures import LiDARInstance3DBoxes, LiDARPoints
        from ..nn import bev_ops
        self.torch, self.collate, self.bev_ops = torch, pseudo_collate, bev_ops
        self.Points, self.Boxes = LiDARPoints, LiDARInstance3DBoxes
        cfg = Config.fromfile(config)
        init_default_scope('mmdet3d')
        if cfg.model.get('img_backbone') and cfg.model.img_backbone.get('init_cfg'):
            cfg.model.img_backbone.init_cfg = None         # the checkpoint has these weights
        self.model = MODELS.build(cfg.model)
        state = _load_mmengine(checkpoint)
        result = self.model.load_state_dict(state.get('state_dict', state), strict=False)
        if result.missing_keys:
            raise RuntimeError(f'{len(result.missing_keys)} weights are missing from the '
                               f'checkpoint, e.g. {result.missing_keys[:3]}')
        self.model.to(device).eval()
        pipeline = cfg.get('test_pipeline') or cfg.test_dataloader.dataset.pipeline
        self.camera = any('Image' in t.type for t in pipeline)
        history = [t.sweeps_num for t in pipeline if t.type == 'LoadPointsFromMultiSweeps']
        self.sweeps = 1 + sum(history)
        self.pipeline = Compose([t for t in pipeline if t.type not in self.LOADERS])
        self.order = _reorder(cfg.class_names)
        self.device, self.aug = device, None
        if gpu_images and self.camera:
            steps = self.pipeline.transforms
            self.aug = next(s for s in steps if type(s).__name__ == 'ImageAug3D')
            self.pipeline.transforms = [s for s in steps if s is not self.aug]
        if fast:
            self._speed_up()
        if half and getattr(self.model, 'img_backbone', None) is not None:
            net = self.model.img_backbone
            net.forward = torch.autocast('cuda', torch.float16)(net.forward)

    def _speed_up(self):
        from concurrent.futures import ThreadPoolExecutor

        torch, net, bev_ops = self.torch, self.model, self.bev_ops
        layer = getattr(net, 'pts_voxel_layer', None)
        if (hasattr(net, 'voxelize') and getattr(net, 'voxelize_reduce', False)
                and getattr(layer, 'max_num_points', -1) > 0):
            low, grid = list(layer.point_cloud_range[:3]), layer.grid_size.tolist()

            def voxelize(points):
                out = [bev_ops.voxel_means(p, low, list(layer.voxel_size), grid,
                                           layer.max_num_points, layer.max_voxels[1])
                       for p in points]
                coords = [torch.nn.functional.pad(o[1], (1, 0), value=k)
                          for k, o in enumerate(out)]
                return torch.cat([o[0] for o in out]), torch.cat(coords), torch.cat(
                    [o[2] for o in out])
            net.voxelize = voxelize
        view = getattr(net, 'view_transform', None)
        if all(hasattr(view, a) for a in ('bev_pool', 'dx', 'bx', 'nx')):
            cells = view.nx.tolist()
            view.bev_pool = lambda geometry, x: bev_ops.bev_pool(
                geometry, x, view.bx - view.dx / 2, view.dx, cells)
        # Scale the six images in parallel; Pillow releases the interpreter lock.
        pool = ThreadPoolExecutor(6)

        def parallel(step):
            def run(data):
                parts = list(pool.map(lambda x: step({**data, 'img': [x]}), data['img']))
                merged = {k: [p[k][0] for p in parts] for k in ('img', 'img_aug_matrix')}
                return {**data, **merged}
            return run
        self.pipeline.transforms = [parallel(s) if type(s).__name__ == 'ImageAug3D' else s
                                    for s in self.pipeline.transforms]

    def _gpu_images(self, frame):
        return self.bev_ops.load_images(frame, self.device)

    def run(self, frame):
        points = np.array(frame['points'][:frame['sweep_sizes'][:self.sweeps].sum()], np.float32)
        data = {'points': self.Points(self.torch.from_numpy(points), points_dim=5),
                'box_type_3d': self.Boxes, 'box_mode_3d': 0, 'sample_idx': 0}
        gpu = None
        if self.camera:
            if self.aug is not None:
                gpu = self._gpu_images(frame)
                shape = tuple(gpu.shape[-2:])
                gpu, T = self.bev_ops.scale_images(gpu, float(np.mean(self.aug.resize_lim)),
                                                   self.aug.final_dim)
                data['img_aug_matrix'] = [T] * len(gpu)
            else:
                images = _images(frame)
                shape, data['img'] = images.shape[1:3], list(images)
            n = len(frame['intrinsics'])
            K = np.tile(np.eye(4, dtype=np.float32), (n, 1, 1))
            K[:, :3, :3] = frame['intrinsics']
            to_cam = np.linalg.inv(frame['cam_to_lidar']).astype(np.float32)
            data.update(cam2img=K,
                        ori_cam2img=K.copy(), lidar2cam=to_cam, lidar2img=K @ to_cam,
                        cam2lidar=frame['cam_to_lidar'].astype(np.float64), img_shape=shape,
                        ori_shape=shape, pad_shape=shape, scale_factor=1.0, num_views=n)
        batch = self.collate([self.pipeline(data)])
        if gpu is not None:
            batch['inputs']['img'] = [gpu]
        with self.torch.inference_mode():
            pred = self.model.test_step(batch)[0].pred_instances_3d
        b = pred.bboxes_3d
        boxes = self.torch.cat([b.gravity_center, b.dims, b.tensor[:, 6:9]], 1).cpu().numpy()
        return {'boxes': boxes, 'scores': pred.scores_3d.cpu().numpy(),
                'labels': self.order[pred.labels_3d.cpu().numpy()]}


@register('surround_model', 'cuda_bevfusion')
class CudaBevFusion:
    """BEVFusion from NVIDIA's Lidar_AI_Solution: C++, CUDA kernels and TensorRT instead of
    PyTorch. scripts/setup_cuda_bevfusion.sh compiles it and builds the TensorRT engines.

    variant: swint (most accurate), resnet50, or resnet50int8 (fastest).
    """

    SCALE, SIZE = 0.48, (256, 704)                         # fixed in their code

    def __init__(self, root, variant='resnet50int8'):
        _enter(root)
        import ctypes
        for lib in ('libspconv.so', 'libbevfusion_core.so'):
            ctypes.CDLL(os.path.abspath(f'build/{lib}'), ctypes.RTLD_GLOBAL)
        sys.path.insert(0, os.path.abspath('build'))
        import libpybev
        base = f'model/{variant}'
        parts = [f'{base}/build/camera.backbone.plan', f'{base}/build/camera.vtransform.plan',
                 f'{base}/lidar.backbone.xyz.onnx', f'{base}/build/fuser.plan',
                 f'{base}/build/head.bbox.plan']
        missing = [p for p in parts if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f'{root}: {missing} not found; run the setup script')
        self.core = libpybev.load_bevfusion(*parts, 'int8' if 'int8' in variant else 'fp16')
        if self.core is None:
            raise RuntimeError('CUDA-BEVFusion did not load; see its messages above')

    def run(self, frame):
        images = np.ascontiguousarray(_images(frame))
        if images.shape[1:3] != (900, 1600):
            raise ValueError('CUDA-BEVFusion is compiled for images of 1600 x 900 pixels')
        n = len(images)
        K = np.tile(np.eye(4), (n, 1, 1))
        K[:, :3, :3] = frame['intrinsics']
        crop = np.eye(4)
        crop[0, 0] = crop[1, 1] = self.SCALE
        crop[0, 3] = -(int(1600 * self.SCALE) - self.SIZE[1]) // 2
        crop[1, 3] = -(int(900 * self.SCALE) - self.SIZE[0])
        to_lidar = frame['cam_to_lidar']

        def matrices(a):
            return np.ascontiguousarray(a, np.float32)[None]
        self.core.update(matrices(to_lidar), matrices(K), matrices(K @ np.linalg.inv(to_lidar)),
                         matrices(np.tile(crop, (n, 1, 1))))
        points = np.ascontiguousarray(frame['points'][:300000], np.float16)
        out = self.core.forward(images[None], points, with_normalization=True)
        out = np.array(out, np.float32).reshape(-1, 11)
        # They use an older box convention: width before length, angle from the -y axis.
        yaw = -out[:, 6] - np.pi / 2
        boxes = np.c_[out[:, :3], out[:, 4], out[:, 3], out[:, 5], yaw, out[:, 7:9]]
        boxes[:, 2] += boxes[:, 5] / 2                     # bottom -> centre
        return {'boxes': boxes, 'scores': out[:, 10], 'labels': out[:, 9].astype(int)}


@register('surround_model', 'fshnet')
class FshNet:
    """FSHNet (Liu et al., CVPR 2025): LiDAR-only detector that works on sparse voxels, with
    attention between distant ones.

    Runs the original repository without installing it. Needs spconv; its other compiled parts
    (Triton kernels, torch_scatter, rotated NMS) are replaced here by plain PyTorch.
    """

    SWEEPS = 10                                            # the current one and nine older ones

    def __init__(self, root, checkpoint, config='tools/cfgs/nuscenes_models/fshnet.yaml',
                 device='cuda', max_objects=300):
        checkpoint = os.path.abspath(checkpoint)
        _enter(root)
        import torch
        import yaml
        from ..nn import sparse_ops
        self.torch, self.device, self.max_objects = torch, device, max_objects
        parts = sparse_ops.install_fshnet(os.path.abspath('pcdet'))
        with open(config) as f:
            cfg = yaml.safe_load(f)
        net, data = sparse_ops.attributes(cfg['MODEL']), cfg['DATA_CONFIG']
        size = next(s['VOXEL_SIZE'] for s in data['DATA_PROCESSOR'] if 'VOXEL_SIZE' in s)
        area = np.array(data['POINT_CLOUD_RANGE'], np.float32)
        grid = np.round((area[3:] - area[:3]) / size).astype(np.int64)
        common = {'voxel_size': size, 'grid_size': grid, 'point_cloud_range': area}
        self.model = torch.nn.ModuleDict({
            'vfe': parts['vfe'](net.VFE, num_point_features=5, **common),
            'backbone_3d': parts['backbone'](net.BACKBONE_3D, input_channels=64,
                                             class_names=cfg['CLASS_NAMES'], **common),
            'dense_head': parts['head'](net.DENSE_HEAD, net.DENSE_HEAD.INPUT_FEATURES, 10,
                                        cfg['CLASS_NAMES'], **common)})
        state = _load_numpy(checkpoint)['model_state']
        state = {k: v for k, v in state.items() if k != 'global_step'}
        own = self.model.state_dict()                      # spconv versions order the axes differently
        for k, v in state.items():
            if k in own and v.shape != own[k].shape and v.dim() >= 4:
                state[k] = v.permute(*range(1, v.dim()), 0)
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.order = _reorder(cfg['CLASS_NAMES'])

    def run(self, frame):
        t = self.torch
        points = t.from_numpy(np.array(frame['points'][:frame['sweep_sizes'][:self.SWEEPS].sum()],
                                       np.float32)).to(self.device)
        batch = {'points': t.nn.functional.pad(points, (1, 0)), 'batch_size': 1}
        with t.inference_mode():
            for part in self.model.values():
                batch = part(batch)
        out = batch['final_box_dicts'][0]
        best = out['pred_scores'].argsort(descending=True)[:self.max_objects]
        return {'boxes': out['pred_boxes'][best].float().cpu().numpy(),
                'scores': out['pred_scores'][best].float().cpu().numpy(),
                'labels': self.order[out['pred_labels'][best].cpu().numpy() - 1]}


@register('surround_model', 'streampetr')
class StreamPetr:
    """Camera-only detector with memory (Wang et al., ICCV 2023), as ported to mmdet3d 1.x.

    Feed frames in order; the memory is cleared when `scene` changes. memory_interval: see Sparse4D.
    half: run the image backbone in 16-bit floating point.
    """

    MEMORY = ('embedding', 'reference_point', 'timestamp', 'egopose', 'velo')

    def __init__(self, root, checkpoint, device='cuda', memory_interval=0.5, half=True):
        _enter(root)
        import torch
        from mmengine.registry import init_default_scope
        init_default_scope('mmdet3d')
        import projects.PETR.petr  # noqa: F401
        from mmdet3d.structures import LiDARInstance3DBoxes
        from projects.StreamPETR.streampetr import StreamPETRInference, preprocess_images
        from projects.StreamPETR.streampetr.config_parts import CLASSES as NAMES
        self.torch, self.device, self.prepare = torch, device, preprocess_images
        self.Boxes, self.order, self.scene = LiDARInstance3DBoxes, _reorder(NAMES), None
        self.memory_interval, self.past = memory_interval, []
        self.model = StreamPETRInference()
        self.model.load_checkpoint(checkpoint)
        self.model.to(device).eval()
        if half:
            full = self.model.extract_img_feat

            def extract(img):
                with torch.autocast('cuda', torch.float16):
                    out = full(img)
                return out.float() if isinstance(out, torch.Tensor) else [f.float() for f in out]
            self.model.extract_img_feat = extract

    def run(self, frame):
        from concurrent.futures import ThreadPoolExecutor
        t = self.torch
        if frame['scene'] != self.scene:
            self.model.reset()
            self.scene, self.past = frame['scene'], []
        head = self.model.pts_bbox_head
        if self.memory_interval:
            self.past, state = _recalled(self.past, frame['time'], self.memory_interval)
            if state is None:
                self.model.reset()
            else:                                          # copies: the head changes them in place
                for k, v in state.items():
                    setattr(head, f'memory_{k}', v.clone())
        images = _images(frame)
        with ThreadPoolExecutor(len(images)) as pool:
            parts = list(pool.map(lambda x: self.prepare([x[..., ::-1].copy()]), images))
        img, ida = t.cat([p[0] for p in parts]), parts[0][1]
        n = len(images)
        K = np.tile(np.eye(4), (n, 1, 1))
        K[:, :3, :3] = np.asarray(ida, np.float64) @ frame['intrinsics']
        E = np.linalg.inv(frame['cam_to_lidar'])
        pose = frame['ego_to_global'] @ frame['lidar_to_ego']

        def tensor(a, dtype=t.float32):
            return t.as_tensor(np.asarray(a), dtype=dtype, device=self.device)[None]
        # Absolute times need float64: float32 cannot tell frames 0.5 s apart.
        data = {'intrinsics': tensor(K), 'extrinsics': tensor(E), 'lidar2img': tensor(K @ E),
                'img_timestamp': tensor(frame['cam_time'], t.float64),
                'timestamp': tensor(frame['time'], t.float64), 'ego_pose': tensor(pose),
                'ego_pose_inv': tensor(np.linalg.inv(pose))}
        H, W = img.shape[-2:]
        metas = [{'pad_shape': [(H, W, 3)] * n, 'scene_token': frame['scene'],
                  'box_type_3d': self.Boxes}]
        with t.inference_mode():
            boxes, scores, labels = self.model.infer(img[None].to(self.device), metas, data)[0]
        if self.memory_interval:
            self.past.append((frame['time'],
                              {k: getattr(head, f'memory_{k}') for k in self.MEMORY}))
        b = (boxes.tensor if hasattr(boxes, 'tensor') else boxes).cpu().numpy().copy()
        b[:, 2] += b[:, 5] / 2                             # bottom -> centre
        return {'boxes': b, 'scores': scores.cpu().numpy(),
                'labels': self.order[labels.cpu().numpy()]}


@register('surround_model', 'streampetr_engine')
class StreamPetrEngine:
    """StreamPETR with TensorRT: the same results as `streampetr`, without PyTorch and MMDetection3D.

    folder: images.engine, head.engine and start.npy, made with nn/export.py and nn/trt.py.
    """

    NAMES = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle',
             'bicycle', 'pedestrian', 'traffic_cone')
    LENGTH, NEW, RANGE = 1024, 256, np.array([61.2, 61.2, 10.0])     # objects kept in the memory

    def __init__(self, folder, memory_interval=0.5, max_objects=300):
        from ..nn.trt import Engine
        folder = os.path.expanduser(folder)
        self.images, self.head = (Engine(os.path.join(folder, f'{n}.engine'))
                                  for n in ('images', 'head'))
        self.head.take('features', self.images, 'features')
        self.start = np.load(os.path.join(folder, 'start.npy'))
        self.order, self.max_objects = _reorder(self.NAMES), max_objects
        self.memory_interval, self.scene, self.past = memory_interval, None, []

    def _empty(self, now, pose):
        """Memory before the first frame: fixed points around the car, and nothing else."""
        n, k = self.LENGTH, len(self.start)
        points, motion = np.zeros((n, 3)), np.zeros((n, 4, 4))
        points[:k], motion[:k] = self.start, np.eye(4)
        return {'embedding': np.zeros((n, 256), np.float32), 'velocity': np.zeros((n, 2)),
                'points': se3.apply(pose, points), 'motion': pose @ motion, 'time': np.full(n, now)}

    def _scale(self, images):
        """Smaller images, and the 3x3 matrix from old to new pixels."""
        from concurrent.futures import ThreadPoolExecutor

        import cv2
        (H, W), (h0, w0) = self.images.max_shape('images')[1:3], images.shape[1:3]
        s = max(H / h0, W / w0)
        w, h = int(w0 * s), int(h0 * s)
        left, top = (w - W) // 2, h - H

        def scale(x):
            return cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)[top:, left:left + W]
        with ThreadPoolExecutor(len(images)) as pool:
            out = np.stack(list(pool.map(scale, images)))
        return out, np.array([[s, 0, -left], [0, s, -top], [0, 0, 1]])

    def run(self, frame):
        now, pose = float(frame['time']), frame['ego_to_global'] @ frame['lidar_to_ego']
        if frame['scene'] != self.scene:
            self.scene, self.past = frame['scene'], []
        if self.memory_interval:
            self.past, old = _recalled(self.past, now, self.memory_interval)
        else:
            old = self.past[-1][1] if self.past else None
        old = old or self._empty(now, pose)
        images, crop = self._scale(_images(frame))
        n, here = len(images), np.linalg.inv(pose)
        K = np.tile(np.eye(4), (n, 1, 1))
        K[:, :3, :3] = crop @ frame['intrinsics']
        self.images.run(images=images)
        inputs = {'intrinsics': K, 'image_to_lidar': frame['cam_to_lidar'] @ np.linalg.inv(K),
                  'embedding': old['embedding'], 'points': se3.apply(here, old['points']),
                  'age': (now - old['time'])[:, None], 'motion': here @ old['motion'],
                  'velocity': old['velocity']}
        scores, boxes, embedding = self.head.run(**{k: v[None] for k, v in inputs.items()})
        scores, boxes, embedding = scores[0], boxes[0].astype(float), embedding[0]

        # The most certain objects join the memory, in world coordinates.
        best = np.argsort(-scores.max(1), kind='stable')[:self.NEW]
        m = self.LENGTH - self.NEW
        new = {'embedding': embedding[best], 'velocity': boxes[best, 8:10],
               'points': se3.apply(pose, boxes[best, :3]), 'time': np.full(self.NEW, now),
               'motion': np.tile(pose, (self.NEW, 1, 1))}
        state = {k: np.concatenate([new[k], old[k][:m]]) for k in new}
        self.past = (self.past if self.memory_interval else []) + [(now, state)]

        flat = scores.ravel()
        top = np.argpartition(-flat, self.max_objects)[:self.max_objects]
        top = top[np.argsort(-flat[top])]
        b, labels = boxes[top // 10], top % 10
        out = np.c_[b[:, :3], np.exp(b[:, 3:6]), np.arctan2(b[:, 6], b[:, 7]), b[:, 8:10]]
        ok = (np.abs(out[:, :3]) <= self.RANGE).all(1)
        return {'boxes': out[ok], 'scores': flat[top][ok], 'labels': self.order[labels[ok]]}


@register('surround_model', 'petr')
class Petr:
    """PETR (Liu et al., ECCV 2022): camera-only detector that adds the 3D position of each image
    region to its features, so that a plain transformer can find objects. No memory.

    Uses the port in the PETR project of MMDetection3D 1.x. half: run the image backbone in 16-bit
    floating point; the 3D positions need full precision.
    """

    SCALE, SIZE = 0.5, (320, 800)

    def __init__(self, root, checkpoint, config='projects/PETR/configs/'
                 'petr_vovnet_gridmask_p4_800x320.py', device='cuda', half=True):
        _enter(root)
        import torch
        from mmdet3d.registry import MODELS
        from mmdet3d.structures import LiDARInstance3DBoxes
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        init_default_scope('mmdet3d')
        import projects.PETR.petr  # noqa: F401
        cfg = Config.fromfile(config)
        self.torch, self.device, self.half = torch, device, half
        self.Boxes, self.order = LiDARInstance3DBoxes, _reorder(cfg.class_names)
        cfg.model.use_grid_mask = False                    # only for training
        self.model = MODELS.build(cfg.model)
        state = _load_mmengine(checkpoint)
        missing = self.model.load_state_dict(state.get('state_dict', state), strict=False)[0]
        if missing:
            raise ValueError(f'{checkpoint} does not fit the model; missing {missing[:5]}')
        self.model.to(device).eval()
        norm = cfg.model.data_preprocessor
        self.mean, self.std = torch.tensor(norm.mean).to(device), torch.tensor(norm.std).to(device)

    def run(self, frame):
        from concurrent.futures import ThreadPoolExecutor

        from PIL import Image
        t, (H, W) = self.torch, self.SIZE
        images = _images(frame)
        n, (h0, w0) = len(images), images.shape[1:3]
        w, h = int(w0 * self.SCALE), int(h0 * self.SCALE)
        left, top = (w - W) // 2, h - H
        box = (left, top, left + W, top + H)
        with ThreadPoolExecutor(n) as pool:
            x = np.stack(list(pool.map(lambda i: np.asarray(Image.fromarray(i).resize((w, h))
                                                            .crop(box)), images)))
        x = t.from_numpy(x[..., ::-1].copy()).to(self.device).float()                      # BGR
        x = ((x - self.mean) / self.std).permute(0, 3, 1, 2)[None]
        K = np.tile(np.eye(4), (n, 1, 1))
        K[:, :3, :3] = frame['intrinsics']
        K[:, :2] *= self.SCALE
        K[:, 0, 2] -= left
        K[:, 1, 2] -= top
        E = np.linalg.inv(frame['cam_to_lidar'])
        metas = [{'img_shape': [(H, W)] * n, 'pad_shape': (H, W), 'lidar2img': list(K @ E),
                  'box_type_3d': self.Boxes}]
        with t.inference_mode():
            with t.autocast('cuda', t.float16, enabled=self.half):
                features = self.model.extract_feat(img=x, img_metas=metas)
            features = [f.float() for f in features]
            out = self.model.pts_bbox_head(features, metas)
            boxes, scores, labels = self.model.pts_bbox_head.get_bboxes(out, metas)[0]
        b = boxes.tensor.float().cpu().numpy()[:, :9].copy()
        b[:, 2] += b[:, 5] / 2                             # bottom -> centre
        return {'boxes': b, 'scores': scores.float().cpu().numpy(),
                'labels': self.order[labels.cpu().numpy()]}


@register('surround_model', 'maptrv2')
class MapTrV2:
    """MapTRv2 (IJCV 2024): draws lane dividers, crossings and road edges around the car from six
    cameras. Our own network in plain PyTorch; only the authors' nuScenes checkpoint is needed."""

    ORDER = np.array([1, 0, 2])                            # its divider, crossing, boundary
    SCALE, PAD = 0.5, 32

    def __init__(self, checkpoint, device='cuda', half=True):
        import torch

        from ..nn import maptr
        self.torch, self.device, self.half = torch, device, half and device != 'cpu'
        state = _load_numpy(checkpoint)
        self.model = maptr.load(state.get('state_dict', state), device)
        self.mean = torch.tensor([123.675, 116.28, 103.53], device=device)[None, :, None, None]
        self.std = torch.tensor([58.395, 57.12, 57.375], device=device)[None, :, None, None]

    def run(self, frame):
        from ..nn.bev_ops import load_images
        t = self.torch
        with t.inference_mode():
            x = load_images(frame, self.device).float()
            h, w = (int(s * self.SCALE) for s in x.shape[-2:])
            x = t.nn.functional.interpolate(x, (h, w), mode='bilinear', align_corners=False)
            x = (x - self.mean) / self.std
            x = t.nn.functional.pad(x, (0, -w % self.PAD, 0, -h % self.PAD))
            # It was trained without the motion of the car between the exposures.
            to_lidar = np.linalg.inv(frame['lidar_to_ego']) @ frame['cam_to_ego']
            cams = [t.as_tensor(np.asarray(a), dtype=t.float32, device=self.device)
                    for a in (frame['intrinsics'], frame['cam_to_ego'], to_lidar)]
            with t.autocast('cuda', t.float16, enabled=self.half):
                scores, lines = self.model(x, *cams, self.SCALE)
        best, label = scores.float().flatten().topk(50)
        line, kind = (label // 3).cpu().numpy(), (label % 3).cpu().numpy()
        return {'map_lines': lines.float().cpu().numpy()[line], 'map_scores': best.cpu().numpy(),
                'map_labels': self.ORDER[kind]}


@register('surround_model', 'front_lanes')
class FrontLanes:
    """Any lane_detector on the front camera, with its lines placed on the road, which is taken to
    be flat. That makes it comparable with models that draw the road lines around the car."""

    def __init__(self, detector):
        from ..registry import build
        from . import lanes
        self.detector, self.to_ground = build('lane_detector', detector), lanes.to_ground

    def run(self, frame):
        image = {k: frame[k][:1] for k in ('images', 'gpu_images', 'jpeg_sizes') if k in frame}
        if 'jpeg' in frame:
            image['jpeg'] = frame['jpeg'][:int(frame['jpeg_sizes'][0])]
        found = self.detector.detect(_images(image)[0])
        T = np.linalg.inv(frame['lidar_to_ego'])
        lines = [self.to_ground(lane.points, frame['intrinsics'][0], frame['cam_to_ego'][0])
                 for lane in found]
        lines = [(p @ T[:3, :3].T + T[:3, 3])[:, :2] for p in lines if len(p) > 1]
        return {'lane_points': np.concatenate(lines) if lines else np.zeros((0, 2)),
                'lane_sizes': np.array([len(p) for p in lines], int)}


@register('surround_model', 'sparse4d')
class Sparse4D:
    """Camera-only models that keep a list of objects instead of a bird's-eye-view grid:
    Sparse4Dv3 (detection and tracking), and SparseDrive and DiffusionDrive (end to end: detection,
    road lines, motion prediction and planning).

    Runs the original repositories without MMCV and without compiling anything. Feed frames in
    order; the memory is cleared when `scene` changes. The planner needs `command`.
    half: run the image backbone in 16-bit floating point; results change slightly.
    memory_interval: the models were trained on frames 0.5 s apart and rely on it; the planners even
    infer the speed from it. When frames come faster, each one continues from the memory of the
    frame about this many seconds earlier. 0 continues from the last frame. `ids` of tracks are
    then only consistent between frames that follow each other in this way.
    """

    COMMANDS = ('right', 'left', 'straight')

    def __init__(self, root, config, checkpoint, device='cuda', half=True, seed=0,
                 memory_interval=0.5):
        checkpoint = os.path.abspath(checkpoint)
        _enter(root)
        import runpy
        import tempfile

        import torch
        from ..nn import bev_ops, mmcv1
        self.torch, self.device, self.bev_ops, self.seed = torch, device, bev_ops, seed
        self.memory_interval, self.past = memory_interval, []
        mmcv1.install()
        plugin = os.path.abspath('projects/mmdet3d_plugin')
        name = 'projects.mmdet3d_plugin'
        mmcv1.package('projects', os.path.dirname(plugin))
        mmcv1.package(name, plugin)
        mmcv1.package(f'{name}.datasets', f'{plugin}/datasets')
        # Their compiled sampling operation and flash-attn are replaced by plain PyTorch.
        ops = mmcv1.package(f'{name}.ops', f'{plugin}/ops')
        ops.deformable_aggregation_function = mmcv1.deformable_aggregation
        ops.feature_maps_format = self._pack
        try:                                               # must not see the empty flash_attn
            import diffusers.schedulers  # noqa: F401
        except ImportError:
            pass                                           # only DiffusionDrive needs it
        for flash in ('flash_attn', 'flash_attn.flash_attn_interface', 'flash_attn.bert_padding'):
            mmcv1.package(flash, '')
        vars(sys.modules['flash_attn.flash_attn_interface']).update(
            flash_attn_unpadded_kvpacked_func=None)
        vars(sys.modules['flash_attn.bert_padding']).update(
            unpad_input=None, pad_input=None, index_first_axis=None)
        import_module(f'{name}.models')
        if os.path.exists(f'{plugin}/models/motion/motion_blocks_v11.py'):
            import_module(f'{name}.models.motion.motion_blocks_v11')   # not in their __init__
        decoder = sys.modules.get(f'{name}.models.motion.decoder')
        if decoder:                                        # theirs goes through NumPy: slow
            decoder.corners_in_box = bev_ops.corners_in_box
        mmcv1.ATTENTION.types['MultiheadFlashAttention'] = mmcv1.FlashAttention

        cfg = runpy.run_path(config)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
        model = cfg['model']
        model['img_backbone'].pop('pretrained', None)
        head = model['head']
        with tempfile.TemporaryDirectory() as folder:      # the checkpoint has the anchors, too
            def anchors(owner, entry, key):
                owner[entry] = f'{folder}/{key}.npy'
                np.save(owner[entry], state[key].numpy())
            if 'det_head' in head:
                for part in ('det_head', 'map_head'):
                    anchors(head[part]['instance_bank'], 'anchor',
                            f'head.{part}.instance_bank.anchor')
                for entry in ('motion_anchor', 'plan_anchor'):
                    anchors(head['motion_plan_head'], entry, f'head.motion_plan_head.{entry}')
            else:
                anchors(head['instance_bank'], 'anchor', 'head.instance_bank.anchor')
            self.model = mmcv1.MODELS.build(model)
        result = self.model.load_state_dict(state, strict=False)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f'The checkpoint does not fit: {result.missing_keys[:3]} missing, '
                               f'{result.unexpected_keys[:3]} unexpected')
        self.model.to(device).eval()
        for m in self.model.modules():
            for part in ('kps_generator', 'anchor_handler'):
                if hasattr(m, part) and hasattr(getattr(m, part), 'to'):
                    getattr(m, part).to(device)
        if half:
            net = self.model.extract_feat

            def extract(*args, **kwargs):
                with torch.autocast('cuda', torch.float16):
                    return net(*args, **kwargs)
            self.model.extract_feat = extract
        norm = cfg['img_norm_cfg']
        self.mean, self.std = (torch.tensor(norm[k], device=device)[:, None, None]
                               for k in ('mean', 'std'))
        self.size = cfg['input_shape'][::-1]
        self.order, self.scene = _reorder(cfg['class_names']), None

    def _pack(self, maps, inverse=False):
        """All scales and cameras in one tensor, in the layout of deformable_aggregation()."""
        t = self.torch
        if inverse:
            features, shapes, _ = maps
            parts = features.split(shapes[0].prod(-1).tolist(), 2)
            return [[p.transpose(2, 3).unflatten(3, s) for p, s in zip(parts, shapes[0].tolist())]]
        features = t.cat([m.flatten(3).transpose(2, 3) for m in maps], 2).float()
        shapes = t.tensor([list(m.shape[-2:]) for m in maps], device=features.device)
        shapes = shapes.expand(features.shape[1], -1, -1)
        area = shapes[0].prod(-1)
        starts = t.cat([area.new_zeros(1), area.cumsum(0)[:-1]]).expand(features.shape[1], -1)
        return [features, shapes, starts]

    def _memories(self):
        return [m for m in self.model.modules()
                if type(m).__name__ in ('InstanceBank', 'InstanceQueue')]

    def _reset(self):
        self.past = []
        for m in self._memories():
            m.reset()

    def _keep(self, v):
        if isinstance(v, list):
            return list(v)
        counter = isinstance(v, self.torch.Tensor) and not v.is_floating_point()
        return v.clone() if counter else v

    def _state(self):
        """The changeable part of the memories. The models change only lists and counters in place,
        so only those are copied."""
        return [{k: self._keep(v) for k, v in vars(m).items() if not k.startswith('_')}
                for m in self._memories()]

    def _recall(self, now):
        """Load the memory of the frame that is closest to `memory_interval` old."""
        if not self.memory_interval:
            self.past = []
            return
        self.past, state = _recalled(self.past, now, self.memory_interval)
        if state is None:                                  # just started: without memory
            for m in self._memories():
                m.reset()
            return
        for m, content in zip(self._memories(), state):
            vars(m).update({k: self._keep(v) for k, v in content.items()})

    def run(self, frame):
        t = self.torch
        if frame['scene'] != self.scene:
            self._reset()
            self.scene = frame['scene']
        img = self.bev_ops.load_images(frame, self.device)
        H, W = img.shape[-2:]
        img, T = self.bev_ops.scale_images(img, max(self.size[0] / H, self.size[1] / W), self.size)
        img = (img.float() - self.mean) / self.std
        n = len(img)
        K = np.tile(np.eye(4), (n, 1, 1))
        K[:, :3, :3] = frame['intrinsics']
        to_pixel = np.array(T, float)
        to_pixel[:2, 2], to_pixel[:2, 3] = to_pixel[:2, 3], 0   # crop before dividing by depth
        project = to_pixel @ K @ np.linalg.inv(frame['cam_to_lidar'])
        pose = frame['ego_to_global'] @ frame['lidar_to_ego']
        command = np.zeros(3)
        command[self.COMMANDS.index(str(frame.get('command', 'straight')))] = 1

        def tensor(a, dtype=t.float32):
            return t.as_tensor(np.asarray(a), dtype=dtype, device=self.device)[None]
        self._recall(frame['time'])
        if self.seed is not None:                          # DiffusionDrive starts from noise
            t.manual_seed(self.seed)
        with t.inference_mode():
            out = self.model.simple_test(
                img[None], projection_mat=tensor(project), gt_ego_fut_cmd=tensor(command),
                image_wh=tensor(np.tile([self.size[1], self.size[0]], (n, 1))),
                timestamp=tensor(frame['time'], t.float64),
                img_metas=[{'T_global': pose, 'T_global_inv': np.linalg.inv(pose),
                            'timestamp': float(frame['time'])}])[0]['img_bbox']
        self.past.append((frame['time'], self._state()))
        out = {k: v.float().cpu().numpy() if isinstance(v, t.Tensor) and v.is_floating_point()
               else v.cpu().numpy() if isinstance(v, t.Tensor) else v for k, v in out.items()}
        result = {'boxes': out['boxes_3d'][:, :9], 'scores': out['scores_3d'],
                  'labels': self.order[out['labels_3d']]}
        if 'instance_ids' in out:
            result['ids'] = out['instance_ids']
        if 'trajs_3d' in out:
            best = out['trajs_score'].argmax(1)
            result['futures'] = out['trajs_3d'][np.arange(len(best)), best]
        if 'vectors' in out:
            result.update(map_lines=np.asarray(out['vectors'], np.float32).reshape(-1, 20, 2),
                          map_scores=np.asarray(out['scores']), map_labels=np.asarray(out['labels']))
        if 'final_planning' in out:                        # LiDAR axes -> x forward, y left
            path = out['final_planning']
            result['trajectory'] = path @ frame['lidar_to_ego'][:2, :2].T.astype(np.float32)
        return result


@register('surround_model', 'occupancy_lss')
class OccupancyLss:
    """Semantic occupancy from cameras, optionally with LiDAR, by lifting image features into a
    voxel grid (DeepDataMiningLearning, ngperception.occupancy).
    """

    MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    LOW, VOXEL, GRID = np.array([-40.0, -40.0, -1.0]), 0.4, (200, 200, 16)

    def __init__(self, root, checkpoint, lidar_fusion=False, backbone='dinov2_base',
                 decoder_layers=4, decoder_hidden=96, refine_iters=2, device='cuda'):
        _enter(root)
        import torch
        from DeepDataMiningLearning.ngperception.occupancy.models.lss_occ import LSSOccupancy
        self.torch, self.device, self.lidar = torch, device, lidar_fusion
        self.model = LSSOccupancy(backbone=backbone, decoder_hidden=decoder_hidden,
                                  decoder_layers=decoder_layers, refine_iters=refine_iters,
                                  lidar_fusion=lidar_fusion)
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        self.model.to(device).eval()

    def voxels(self, frame):
        """Occupied, log count and mean height offset per voxel, from the newest sweep only."""
        p = frame['points'][:frame['sweep_sizes'][0], :3]
        p = p @ frame['lidar_to_ego'][:3, :3].T + frame['lidar_to_ego'][:3, 3]
        ijk = np.floor((p - self.LOW) / self.VOXEL).astype(int)
        ok = ((ijk >= 0) & (ijk < self.GRID)).all(1)
        ijk, z = ijk[ok], p[ok, 2]
        flat = np.ravel_multi_index(ijk.T, self.GRID)
        size = int(np.prod(self.GRID))
        count = np.bincount(flat, minlength=size)
        offset = (z - self.LOW[2]) / self.VOXEL - ijk[:, 2] - 0.5
        mean = np.bincount(flat, offset, size) / np.maximum(count, 1)
        return np.stack([count > 0, np.log1p(count), mean]).reshape(3, *self.GRID)

    def run(self, frame):
        from PIL import Image
        H, W = self.model.image_hw
        images = _images(frame)
        h, w = images.shape[1:3]
        img = np.stack([np.asarray(Image.fromarray(x).resize((W, H))) for x in images])
        img = ((img / 255.0 - self.MEAN) / self.STD).transpose(0, 3, 1, 2)
        K = np.diag([W / w, H / h, 1.0]) @ frame['intrinsics']
        pose = frame['cam_to_ego']

        def tensor(a):
            return self.torch.as_tensor(np.asarray(a, np.float32), device=self.device)[None]
        lidar = tensor(self.voxels(frame)) if self.lidar else None
        with self.torch.inference_mode():
            occ = self.model(tensor(img), tensor(pose[:, :3, :3]), tensor(pose[:, :3, 3]),
                             tensor(K), lidar_vox=lidar)[0]
        return {'occupancy': occ[0].argmax(0).byte().cpu().numpy()}


@register('surround_model', 'flashocc')
class FlashOcc:
    """FlashOcc-4D-Stereo (Yu et al., 2023): semantic occupancy from the cameras of three moments,
    as ported in DeepDataMiningLearning (ngperception.flashocc).

    It was trained with 0.5 s between the moments; `interval` is the least time between them.
    """

    ORDER = [2, 0, 1, 4, 3, 5]                             # its cameras, as indices into CAMERAS
    MEAN, STD = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)
    SIZE, MOMENTS = (256, 704), 3

    def __init__(self, root, checkpoint, interval=0.4, device='cuda'):
        _enter(root)
        import torch
        from DeepDataMiningLearning.ngperception.flashocc.model_stereo import FlashOccBEVStereo4D
        from ..nn import bev_ops
        self.torch, self.bev_ops, self.device, self.interval = torch, bev_ops, device, interval
        self.model, missing, unexpected = FlashOccBEVStereo4D.from_official_checkpoint(checkpoint)
        if missing or unexpected:
            raise RuntimeError(f'The checkpoint does not fit: {missing[:3]} {unexpected[:3]}')
        self.model.to(device).eval()
        self.scene, self.past = None, []

    def run(self, frame):
        t = self.torch
        if frame['scene'] != self.scene:
            self.scene, self.past = frame['scene'], []
        img = self.bev_ops.load_images(frame, self.device)[self.ORDER]
        W = img.shape[-1]
        img, T = self.bev_ops.scale_images(img, self.SIZE[1] / W, self.SIZE)
        # Blue and red are swapped but the averages are not; the weights were trained this way.
        img = img.flip(1)
        mean, std = (t.tensor(v, device=self.device)[:, None, None] for v in (self.MEAN, self.STD))
        img = (img - mean) / std

        def tensor(a):
            return t.as_tensor(np.asarray(a), dtype=t.float32, device=self.device)
        to_ego, to_lidar = frame['cam_to_ego'][self.ORDER], frame['cam_to_lidar'][self.ORDER]
        to_global = (frame['ego_to_global'] @ frame['lidar_to_ego'] @ to_lidar
                     @ np.linalg.inv(to_ego))              # pose of the vehicle at each exposure
        now = {'time': frame['time'], 'img': img, 'to_ego': to_ego, 'to_global': to_global,
               'K': frame['intrinsics'][self.ORDER]}
        moments = [now]
        for old in reversed(self.past):
            if len(moments) < self.MOMENTS and moments[-1]['time'] - old['time'] >= self.interval:
                moments.append(old)
        moments += [moments[-1]] * (self.MOMENTS - len(moments))
        self.past = [m for m in self.past if now['time'] - m['time'] < 5 * self.interval] + [now]
        n = 6 * self.MOMENTS
        turn, shift = np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 3))
        turn[:, :2, :2], shift[:, :2] = T[:2, :2], T[:2, 3]
        # Positions relative to the present, as global coordinates are too large for float32.
        origin = np.linalg.inv(frame['ego_to_global'])
        inputs = [t.stack([m['img'] for m in moments], 1).flatten(0, 1),
                  tensor(np.concatenate([m['to_ego'] for m in moments])),
                  tensor(np.concatenate([origin @ m['to_global'] for m in moments])),
                  tensor(np.concatenate([m['K'] for m in moments])), tensor(turn), tensor(shift),
                  tensor(np.eye(3))]
        with t.no_grad():
            occ = self.model([x[None] for x in inputs])
        return {'occupancy': occ[0].argmax(0).byte().cpu().numpy()}


@register('surround_model', 'alpamayo')
class Alpamayo:
    """Alpamayo 1.5, an end-to-end vision-language-action model (NVIDIA, 10 B parameters).

    Needs about 22 GB of GPU memory and its own environment. It reads clips of the PhysicalAI-AV
    dataset by itself: frame = {'clip': id}. Weights are for non-commercial research only.
    """

    def __init__(self, root, checkpoint='nvidia/Alpamayo-1.5-10B', seed=42, max_text=256,
                 device='cuda'):
        _enter(root)
        import torch
        from alpamayo1_5 import helper
        from alpamayo1_5.load_physical_aiavdataset import load_physical_aiavdataset
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        self.torch, self.helper, self.load = torch, helper, load_physical_aiavdataset
        self.seed, self.max_text, self.device = seed, max_text, device
        self.model = Alpamayo1_5.from_pretrained(checkpoint, dtype=torch.bfloat16,
                                                 attn_implementation='sdpa').to(device)
        self.processor = helper.get_processor(self.model.tokenizer)

    def run(self, frame):
        import time
        t, d = self.torch, self.load(frame['clip'])
        message = self.helper.create_message(d['image_frames'].flatten(0, 1),
                                             camera_indices=d['camera_indices'])
        tokens = self.processor.apply_chat_template(
            message, tokenize=True, add_generation_prompt=False, continue_final_message=True,
            return_dict=True, return_tensors='pt')
        inputs = self.helper.to_device(
            {'tokenized_data': tokens, 'ego_history_xyz': d['ego_history_xyz'],
             'ego_history_rot': d['ego_history_rot']}, self.device)
        t.cuda.manual_seed_all(self.seed)
        t0 = time.perf_counter()
        with t.inference_mode(), t.autocast('cuda', dtype=t.bfloat16):
            pred, _, extra = self.model.sample_trajectories_from_data_with_vlm_rollout(
                data=inputs, top_p=0.98, temperature=0.6, num_traj_samples=1,
                max_generation_length=self.max_text, return_extra=True)
        text = extra['cot'][0][0][0] if extra.get('cot') is not None else ''
        return {'trajectory': pred[0, 0, 0].float().cpu().numpy()[:, :2],
                'truth': d['ego_future_xyz'][0, 0].float().cpu().numpy()[:, :2],
                'reasoning': str(text), 'model_ms': (time.perf_counter() - t0) * 1e3}
