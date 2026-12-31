"""nuScenes validation data and metrics for the surround-view models.

Needs the nuscenes-devkit package and the trainval data; NUSCENES_ROOT points to the folder that
contains samples/, sweeps/ and v1.0-trainval/.
"""
import os
import pickle

import numpy as np

from . import se3
from .modules.surround import CAMERAS, CLASSES

SWEEPS = 10                                                # in addition to the current one


def _pose(record):
    from scipy.spatial.transform import Rotation
    w, x, y, z = record['rotation']
    return se3.make(Rotation.from_quat([x, y, z, w]).as_matrix(), record['translation'])


def build_index(nusc, scenes):
    """Everything needed to load the frames of these scenes, in order, without the devkit."""
    index = []
    for scene in nusc.scene:
        if scene['name'] not in scenes:
            continue
        token = scene['first_sample_token']
        while token:
            sample = nusc.get('sample', token)

            def sensor(sd):
                calib = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
                return (_pose(calib), _pose(nusc.get('ego_pose', sd['ego_pose_token'])),
                        sd['timestamp'] * 1e-6, sd['filename'], calib)
            sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            to_ego, to_global, time, name, _ = sensor(sd)
            from_global = se3.inv(to_global @ to_ego)
            sweeps = []
            while sd['prev'] and len(sweeps) < SWEEPS:
                sd = nusc.get('sample_data', sd['prev'])
                a, b, t, f, _ = sensor(sd)
                sweeps.append((f, from_global @ b @ a, time - t))
            cams = []
            for cam in CAMERAS:
                a, b, t, f, calib = sensor(nusc.get('sample_data', sample['data'][cam]))
                cams.append((f, np.array(calib['camera_intrinsic']), a, from_global @ b @ a, t))
            index.append({'token': token, 'scene': scene['name'], 'time': time, 'lidar': name,
                          'lidar_to_ego': to_ego, 'ego_to_global': to_global, 'sweeps': sweeps,
                          'cameras': cams})
            token = sample['next']
    return index


class NuScenesFrames:
    """Loads frames described by build_index()."""

    def __init__(self, root, index, jpeg=False):
        self.root, self.index, self.jpeg = root, index, jpeg   # jpeg: leave decoding to the model

    def __len__(self):
        return len(self.index)

    def _points(self, name):
        path = os.path.join(self.root, name)
        return np.fromfile(path, np.float32).reshape(-1, 5).copy()

    def __getitem__(self, i):
        from PIL import Image
        r = self.index[i]
        now = self._points(r['lidar'])
        now[:, 4] = 0
        clouds = [now]
        far = (np.abs(now[:, :2]) >= 1.0).any(1)           # drop returns from the vehicle itself
        # At the start of a scene there is no history, so the first sweep is repeated.
        for name, T, age in r['sweeps']:
            p = self._points(name)
            p = p[(np.abs(p[:, :2]) >= 1.0).any(1)]
            p[:, :3] = p[:, :3] @ T[:3, :3].T + T[:3, 3]
            p[:, 4] = age
            clouds.append(p)
        if not r['sweeps']:
            clouds += [now[far]] * SWEEPS
        files, K, to_ego, to_lidar, times = zip(*r['cameras'])
        files = [os.path.join(self.root, f) for f in files]
        if self.jpeg:
            raw = [np.fromfile(f, np.uint8) for f in files]
            images = {'jpeg': np.concatenate(raw), 'jpeg_sizes': np.array([len(x) for x in raw])}
        else:
            images = {'images': np.stack([np.asarray(Image.open(f).convert('RGB')) for f in files])}
        return {**images,
                'points': np.concatenate(clouds), 'sweep_sizes': np.array([len(c) for c in clouds]),
                'intrinsics': np.stack(K),
                'cam_to_ego': np.stack(to_ego), 'cam_to_lidar': np.stack(to_lidar),
                'cam_time': np.array(times), 'time': r['time'], 'scene': r['scene'],
                'token': r['token'], 'lidar_to_ego': r['lidar_to_ego'],
                'ego_to_global': r['ego_to_global']}


def load_index(nusc, split, cache=None):
    """Index of an official split; the cache avoids rebuilding it."""
    if cache and os.path.exists(cache):
        with open(cache, 'rb') as f:                       # written below
            return pickle.load(f)
    from nuscenes.utils import splits
    index = build_index(nusc, set(getattr(splits, split)))
    if cache:
        with open(cache + '.tmp', 'wb') as f:
            pickle.dump(index, f)
        os.replace(cache + '.tmp', cache)
    return index


# ---------------------------------------------------------------- detection metric
_MOVING = {'car': 'vehicle.moving', 'truck': 'vehicle.moving', 'bus': 'vehicle.moving',
           'construction_vehicle': 'vehicle.moving', 'trailer': 'vehicle.moving',
           'bicycle': 'cycle.with_rider', 'motorcycle': 'cycle.with_rider',
           'pedestrian': 'pedestrian.moving', 'barrier': '', 'traffic_cone': ''}
_STILL = {'car': 'vehicle.parked', 'truck': 'vehicle.parked', 'bus': 'vehicle.stopped',
          'construction_vehicle': 'vehicle.parked', 'trailer': 'vehicle.parked',
          'bicycle': 'cycle.without_rider', 'motorcycle': 'cycle.without_rider',
          'pedestrian': 'pedestrian.standing', 'barrier': '', 'traffic_cone': ''}


def global_boxes(result, record, limit=500):
    """Model output -> nuScenes detection dicts in the global frame."""
    from scipy.spatial.transform import Rotation
    T = record['ego_to_global'] @ record['lidar_to_ego']
    order = np.argsort(-result['scores'])[:limit]
    b, scores = result['boxes'][order].astype(float), result['scores'][order]
    names = [CLASSES[k] for k in result['labels'][order]]
    centre = se3.apply(T, b[:, :3])
    yaw = Rotation.from_euler('z', b[:, 6]).as_matrix().reshape(-1, 3, 3)
    q = Rotation.from_matrix((T[:3, :3] @ yaw).reshape(-1, 3, 3)).as_quat().reshape(-1, 4)
    v = np.c_[b[:, 7:9], np.zeros(len(b))] @ T[:3, :3].T
    return [{'sample_token': record['token'], 'translation': centre[i].tolist(),
             'size': b[i, [4, 3, 5]].tolist(), 'rotation': q[i, [3, 0, 1, 2]].tolist(),
             'velocity': v[i, :2].tolist(), 'detection_name': n, 'detection_score': float(scores[i]),
             'attribute_name': (_MOVING if np.hypot(*b[i, 7:9]) > 0.2 else _STILL)[n]}
            for i, n in enumerate(names)]


class DetectionMetric:
    """The official nuScenes detection score, also usable on a subset of the frames."""

    def __init__(self, nusc, split, tokens):
        from nuscenes.eval.common.config import config_factory
        from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt
        from nuscenes.eval.detection.data_classes import DetectionBox
        self.nusc, self.cfg, self.tokens = nusc, config_factory('detection_cvpr_2019'), tokens

        def prepare(boxes):
            return filter_eval_boxes(nusc, add_center_dist(nusc, boxes), self.cfg.class_range)
        self.prepare = prepare
        self.truth = prepare(self._subset(load_gt(nusc, split, DetectionBox).boxes))

    def _subset(self, boxes):
        from nuscenes.eval.common.data_classes import EvalBoxes
        out = EvalBoxes()
        for t in self.tokens:
            out.add_boxes(t, boxes[t])
        return out

    def __call__(self, detections):
        """detections: {token: list from global_boxes()} -> metrics."""
        from nuscenes.eval.detection.data_classes import DetectionBox
        from nuscenes.eval.detection.evaluate import DetectionEval
        boxes = {t: [DetectionBox.deserialize(d) for d in detections[t]] for t in self.tokens}
        ev = DetectionEval.__new__(DetectionEval)          # skip its check for the full split
        ev.nusc, ev.cfg, ev.verbose, ev.sample_tokens = self.nusc, self.cfg, False, self.tokens
        ev.gt_boxes, ev.pred_boxes = self.truth, self.prepare(self._subset(boxes))
        s = ev.evaluate()[0].serialize()
        ap = s['mean_dist_aps']
        return {'NDS': s['nd_score'], 'mAP': s['mean_ap'], 'AP_car': ap['car'],
                'AP_pedestrian': ap['pedestrian'], 'AP_bicycle': ap['bicycle'],
                'pos_err_m': s['tp_errors']['trans_err'], 'vel_err': s['tp_errors']['vel_err']}


# ---------------------------------------------------------------- occupancy metric
class OccupancyMetric:
    """Occ3D-nuScenes: mean IoU of 17 classes over the voxels visible to the cameras."""

    FREE = 17

    def __init__(self):
        self.confusion = np.zeros((18, 18), np.int64)

    def add(self, pred, truth, visible):
        k = truth[visible].astype(np.int64) * 18 + pred[visible]
        self.confusion += np.bincount(k, minlength=324).reshape(18, 18)

    def result(self):
        c = self.confusion
        tp = np.diag(c).astype(float)
        iou = tp / np.maximum(c.sum(0) + c.sum(1) - tp, 1)
        occupied = c[:17, :17].sum()                       # occupied in both, any class
        union = c.sum() - c[17, 17]
        return {'mIoU': float(iou[:17].mean()), 'geo_IoU': float(occupied / max(union, 1)),
                'IoU_car': float(iou[4]), 'IoU_pedestrian': float(iou[7]),
                'IoU_road': float(iou[11])}


def load_occupancy(root, record):
    """Ground truth of Occ3D: (classes, visible to cameras), or None when missing."""
    path = os.path.join(root, 'gts', record['scene'], record['token'], 'labels.npz')
    if not os.path.exists(path):
        return None
    with np.load(path) as z:
        return z['semantics'], z['mask_camera'].astype(bool)
