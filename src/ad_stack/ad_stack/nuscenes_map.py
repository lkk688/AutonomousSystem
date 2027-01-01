"""Road lines from the nuScenes map expansion, as labels and metrics for online mapping and lanes.

Needs shapely and the JSON files of the map expansion pack v1.3, in $NUSCENES_ROOT/maps/expansion or
in the folder NUSCENES_MAP_ROOT.
The labels follow MapTR (Liao et al., ICLR 2023): lines within 15 m to the sides and 30 m ahead
and behind, in the LiDAR frame (x right, y forward).
"""
import json
import os

import numpy as np

from .modules.surround import MAP_CLASSES

AREA = (15.0, 30.0)                                        # half width, half length
LIMITS = (0.5, 1.0, 1.5)                                   # metres, for the average precision


def _parts(geometry, kind='LineString'):
    """The non-empty lines (or polygons) in any shapely geometry."""
    if geometry.is_empty:
        return []
    if geometry.geom_type == kind:
        return [geometry]
    return [p for g in getattr(geometry, 'geoms', ()) for p in _parts(g, kind)]


class RoadMap:
    """One of the four maps."""

    def __init__(self, path):
        import shapely
        from shapely.geometry import LineString, Polygon
        with open(path) as f:
            data = json.load(f)
        node = {n['token']: (n['x'], n['y']) for n in data['node']}
        line = {k['token']: k['node_tokens'] for k in data['line']}
        area = {k['token']: k for k in data['polygon']}

        def polygon(record):
            p = area[record['polygon_token']]
            return Polygon([node[t] for t in p['exterior_node_tokens']],
                           [[node[t] for t in h['node_tokens']] for h in p['holes']
                            if h['node_tokens']])
        lines = [LineString([node[t] for t in line[r['line_token']]])
                 for layer in ('road_divider', 'lane_divider') for r in data[layer]
                 if len(line[r['line_token']]) > 1]
        self.layers = {'divider': lines,
                       'crossing': [polygon(r) for r in data['ped_crossing']],
                       'road': [polygon(r) for k in ('road_segment', 'lane') for r in data[k]]}
        self.layers = {k: np.array([g for g in v if g.is_valid], object)
                       for k, v in self.layers.items()}
        self.trees = {k: shapely.STRtree(v) for k, v in self.layers.items()}

    def around(self, pose):
        """{class: [points [N, 2], ...]} in the frame given by its 4x4 pose in the map."""
        from shapely import affinity, ops
        from shapely.geometry import box
        yaw = np.arctan2(pose[1, 0], pose[0, 0])
        c, s, (x, y) = np.cos(yaw), np.sin(yaw), pose[:2, 3]
        w, h = AREA
        patch = affinity.affine_transform(box(-w, -h, w, h), [c, -s, s, c, x, y])
        back = [c, s, -s, c, -c * x - s * y, s * x - c * y]

        def get(layer):
            near = self.layers[layer][self.trees[layer].query(patch)]
            cut = [g.intersection(patch) for g in near]
            return [affinity.affine_transform(g, back) for g in cut if not g.is_empty]

        def outline(shapes, margin):
            """Border of the joined shapes, without the border of the patch itself."""
            inner = box(-w - margin, -h - margin, w + margin, h + margin)
            out = []
            for p in _parts(ops.unary_union(shapes), 'Polygon'):
                for ring in (p.exterior, *p.interiors):
                    cut = ring.intersection(inner)
                    lines = _parts(cut, 'LinearRing') or _parts(cut)
                    out += _parts(ops.linemerge(lines)) if len(lines) > 1 else lines
            return out
        found = {'divider': [p for g in get('divider') for p in _parts(g)],
                 'crossing': outline(get('crossing'), 0.2), 'boundary': outline(get('road'), -0.2)}
        return {k: [np.array(g.coords)[:, :2] for g in found[k] if g.length > 0]
                for k in MAP_CLASSES}


def resample(line, n=100):
    """n points at equal distances along the line."""
    step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.linspace(0, step[-1], n)
    return np.stack([np.interp(at, step, line[:, k]) for k in (0, 1)], 1)


class MapLabels:
    """Labels for the frames of an index made by nuscenes_data.build_index()."""

    def __init__(self, nusc):
        self.root = os.path.expanduser(os.environ.get('NUSCENES_MAP_ROOT') or os.path.join(
            nusc.dataroot, 'maps', 'expansion'))
        if not os.path.isdir(self.root):
            raise FileNotFoundError(f'{self.root} not found: the map expansion pack is missing')
        self.where = {s['name']: nusc.get('log', s['log_token'])['location'] for s in nusc.scene}
        self.maps = {}

    def __call__(self, record):
        name = self.where[record['scene']]
        if name not in self.maps:
            self.maps[name] = RoadMap(os.path.join(self.root, f'{name}.json'))
        return self.maps[name].around(record['ego_to_global'] @ record['lidar_to_ego'])


def _match(found, scores, labels):
    """For each limit, whether each line (best first) hits a label that is still free."""
    order = np.argsort(-scores, kind='stable')
    hit = np.zeros((len(LIMITS), len(found)), bool)
    if len(labels) and len(found):
        a, b = np.stack([resample(x) for x in found]), np.stack([resample(x) for x in labels])
        d = np.linalg.norm(a[:, None, :, None] - b[None, :, None], axis=-1)
        chamfer = (d.min(3).mean(2) + d.min(2).mean(2)) / 2
        best = chamfer.argmin(1)
        for k, limit in enumerate(LIMITS):
            used = set()
            for i in order:
                if chamfer[i, best[i]] <= limit and best[i] not in used:
                    used.add(best[i])
                    hit[k, i] = True
    return hit


def _precision(hit, scores, total):
    """Area under the precision-recall curve."""
    if not total or not len(hit):
        return 0.0
    hit = hit[np.argsort(-scores, kind='stable')]
    tp = np.cumsum(hit)
    recall = np.r_[0, tp / total, 1]
    precision = np.r_[0, tp / np.arange(1, len(hit) + 1), 0]
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float((np.diff(recall) * precision[1:]).sum())


class MapMetric:
    """Average precision of road lines, with the mean distance between lines as the criterion."""

    def __init__(self, nusc, index):
        labels = MapLabels(nusc)
        self.labels = {r['token']: labels(r) for r in index}

    def __call__(self, results):
        """results: {token: result with map_lines, map_labels and map_scores}"""
        out = {}
        for c, name in enumerate(MAP_CLASSES):
            hits, scores, total = [], [], 0
            for token, r in results.items():
                pick = r['map_labels'] == c
                s = np.asarray(r['map_scores'])[pick]
                hits.append(_match(np.asarray(r['map_lines'], float)[pick], s,
                                   self.labels[token][name]))
                scores.append(s)
                total += len(self.labels[token][name])
            hits, scores = np.concatenate(hits, 1), np.concatenate(scores)
            out[f'AP_{name}'] = float(np.mean([_precision(h, scores, total) for h in hits]))
        return {'mAP': float(np.mean(list(out.values()))), **out}


class LaneMetric:
    """Lines on the road ahead, compared as points, so that lane detectors in one camera and
    models of the whole surroundings can share a table.

    precision: share of the found points within `near` metres of a mapped line (divider or road
    boundary); recall: share of the mapped points with a found one nearby. Counted between
    `start` and `end` metres ahead of the LiDAR and `side` metres to the sides, where the camera sees.
    """

    def __init__(self, nusc, index, near=0.5, start=6.0, end=30.0, side=8.0):
        labels = MapLabels(nusc)
        self.near, self.start, self.end, self.side = near, start, end, side
        self.labels = {}
        for r in index:
            lab = labels(r)
            self.labels[r['token']] = self.points(lab['divider'] + lab['boundary'])

    def points(self, lines):
        out = []
        for line in lines:
            length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
            if length > 0:
                out.append(resample(np.asarray(line, float), max(2, int(length / 0.25))))
        p = np.concatenate(out) if out else np.zeros((0, 2))
        return p[(p[:, 1] > self.start) & (p[:, 1] < self.end) & (np.abs(p[:, 0]) < self.side)
                 & (np.abs(p[:, 0]) < 0.7 * p[:, 1])]      # inside the view of the front camera

    def __call__(self, results):
        """results: {token: [lines [N, 2] in the LiDAR frame]}"""
        from scipy.spatial import cKDTree
        found_ok = found_all = label_ok = label_all = 0
        for token, lines in results.items():
            a, b = self.points(lines), self.labels[token]
            found_all, label_all = found_all + len(a), label_all + len(b)
            if len(a) and len(b):
                found_ok += (cKDTree(b).query(a)[0] < self.near).sum()
                label_ok += (cKDTree(a).query(b)[0] < self.near).sum()
        p, r = found_ok / max(found_all, 1), label_ok / max(label_all, 1)
        return {'F1': 2 * p * r / max(p + r, 1e-9), 'precision': p, 'recall': r}
