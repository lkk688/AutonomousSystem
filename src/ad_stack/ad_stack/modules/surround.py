"""Large pre-trained models that see all around the vehicle.

surround_model: run(frame) -> dict

frame (made by nuscenes_data.NuScenesFrames, or from live sensors):
  points         [N, 5]  x, y, z, intensity 0..255, age in seconds; LiDAR frame
  sweep_sizes    points per sweep; the current one comes first, then up to ten older ones
  images         [6, H, W, 3]  RGB, in the order of CAMERAS
  jpeg, jpeg_sizes   instead of images: six JPEG files one after the other, and their sizes
  intrinsics     [6, 3, 3]
  cam_to_lidar   [6, 4, 4]  includes the vehicle motion between the two exposures
  cam_to_ego, lidar_to_ego, ego_to_global   calibration and pose
  time, cam_time, scene

result, depending on the model:
  boxes [M, 9]  x, y, z (centre), length, width, height, yaw, vx, vy in the LiDAR frame,
                with labels [M] (index into CLASSES) and scores [M]
  occupancy [200, 200, 16]  class per 0.4 m voxel in the vehicle frame, 17 = free
  trajectory [T, 2]  future positions, x forward and y left

The models themselves are not part of this package: they are imported from checkouts whose paths
are given in the config.
"""
import os
import sys
from importlib import import_module

import numpy as np

from ..registry import register

CLASSES = ('car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier', 'motorcycle',
           'bicycle', 'pedestrian', 'traffic_cone')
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
    """Load a checkpoint that also contains training logs, still without running its code."""
    import torch
    from mmengine.logging.history_buffer import HistoryBuffer
    # NumPy 2 moved these two functions; checkpoints name the old location.
    core = import_module('numpy._core.multiarray' if np.__version__[0] != '1'
                         else 'numpy.core.multiarray')
    allowed = [HistoryBuffer, np.ndarray, np.dtype, *{type(np.dtype(t)) for t in 'fdilqLQ?'},
               *((getattr(core, f), f'numpy.core.multiarray.{f}') for f in ('_reconstruct', 'scalar'))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location='cpu', weights_only=True)


def _images(frame):
    """The six images as RGB arrays, also when the frame holds JPEG files."""
    if 'images' in frame:
        return frame['images']
    import io

    from PIL import Image
    parts = np.split(frame['jpeg'], np.cumsum(frame['jpeg_sizes'])[:-1])
    return np.stack([np.asarray(Image.open(io.BytesIO(p.tobytes())).convert('RGB'))
                     for p in parts])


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
        if 'images' in frame:
            x = self.torch.from_numpy(np.ascontiguousarray(frame['images']))
            return x.to(self.device).permute(0, 3, 1, 2)
        return self.bev_ops.decode_jpegs(frame['jpeg'], frame['jpeg_sizes'], self.device)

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


@register('surround_model', 'streampetr')
class StreamPetr:
    """Camera-only detector with memory (Wang et al., ICCV 2023), as ported to mmdet3d 1.x.

    Feed frames in order; the memory is cleared when `scene` changes.
    """

    def __init__(self, root, checkpoint, device='cuda'):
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
        self.model = StreamPETRInference()
        self.model.load_checkpoint(checkpoint)
        self.model.to(device).eval()

    def run(self, frame):
        t = self.torch
        if frame['scene'] != self.scene:
            self.model.reset()
            self.scene = frame['scene']
        images = _images(frame)
        img, ida = self.prepare([x[..., ::-1].copy() for x in images])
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
        b = (boxes.tensor if hasattr(boxes, 'tensor') else boxes).cpu().numpy().copy()
        b[:, 2] += b[:, 5] / 2                             # bottom -> centre
        return {'boxes': b, 'scores': scores.cpu().numpy(),
                'labels': self.order[labels.cpu().numpy()]}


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
