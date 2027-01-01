"""Lane line detection in one forward camera.

lane_detector: detect(image[H, W, 3] RGB) -> list of Lane, points in pixels of that image

The learned detectors were trained on CULane images (1640 x 590 pixels, horizon at 42 % of the
height) or TuSimple. For another camera set `horizon`, the image row of the horizon divided by the
image height: the part of the image that looks like the training images is then cut out first.
"""
import os
from dataclasses import dataclass, field

import numpy as np

from ..registry import register


@dataclass
class Lane:
    points: np.ndarray                     # [K, 2] x, y in pixels, from near to far
    score: float = 1.0


@dataclass
class View:
    """The window of an image that a detector sees; it may reach beyond the image."""
    x: float
    y: float
    width: float
    height: float
    horizon: float = field(default=0.42, repr=False)

    @classmethod
    def of(cls, shape, horizon, like):
        """like: (width, height, row of the horizon) of the training images."""
        h, w = shape[:2]
        if horizon is None:
            return cls(0, 0, w, h)
        height = w * like[1] / like[0]
        return cls(0, horizon * h - like[2] / like[1] * height, w, height)

    def cut(self, image, top, size):
        """Part of the window from the relative height `top` down, scaled to size (h, w)."""
        import cv2
        h, w = size
        y0 = self.y + top * self.height
        scale = np.array([self.width / w, (self.height * (1 - top)) / h])
        # Pixel centres: (u + 0.5) * scale - 0.5, the convention of cv2.resize.
        move = np.array([self.x, y0]) + scale / 2 - 0.5
        M = np.array([[scale[0], 0, move[0]], [0, scale[1], move[1]]])
        inside = y0 >= 0 and y0 + scale[1] * h <= image.shape[0] + 0.5
        if inside and self.x == 0 and float(y0).is_integer():        # identical to training
            return cv2.resize(image[int(y0):int(round(y0 + scale[1] * h))], (w, h),
                              interpolation=cv2.INTER_LINEAR)
        return cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT)

    def pixels(self, x, y):
        """Relative window coordinates (0..1) -> image pixels."""
        return np.stack([self.x + np.asarray(x) * self.width,
                         self.y + np.asarray(y) * self.height], 1)


CULANE, TUSIMPLE = (1640, 590, 248), (1280, 720, 240)


def _path(weights):
    path = os.path.expanduser(weights)
    if not os.path.isabs(path):
        path = os.path.join(os.path.expanduser(os.environ.get('MODEL_ROOT', '.')), path)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found. Set MODEL_ROOT or give a full path; '
                                'see "Lane detection" in the README for the download.')
    return path


# ------------------------------------------------------------------------ classical
@register('lane_detector', 'classical')
class Classical:
    """No training: thin bright stripes on the road, straight segments in them (Hough transform),
    and one curve x(y) per group of segments that meet the bottom of the image together."""

    def __init__(self, horizon=0.42, max_lanes=4, min_points=2, stripe=0.012, contrast=18):
        self.horizon, self.max_lanes, self.min_points = horizon, max_lanes, min_points
        self.stripe, self.contrast = stripe, contrast

    def detect(self, image):
        import cv2
        h, w = image.shape[:2]
        top = int((self.horizon + 0.06) * h)
        grey = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (5, 5), 0)[top:]
        # Keep what is brighter than both sides: a stripe is narrow, a bright car is not.
        kernel = np.ones((1, 2 * int(self.stripe * w) + 1), np.uint8)
        hat = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, kernel)
        found = cv2.HoughLinesP((hat > self.contrast).astype(np.uint8) * 255, 1, np.pi / 180, 40,
                                minLineLength=0.06 * h, maxLineGap=0.05 * h)
        if found is None:
            return []
        s = found.reshape(-1, 4).astype(float)
        s[:, [1, 3]] += top
        dy = s[:, 3] - s[:, 1]
        s, dy = s[np.abs(dy) > 0.3 * np.abs(s[:, 2] - s[:, 0])], dy[np.abs(dy) > 0.3 * np.abs(
            s[:, 2] - s[:, 0])]
        if not len(s):
            return []
        slope = (s[:, 2] - s[:, 0]) / dy                              # dx / dy
        bottom = s[:, 0] + slope * (h - s[:, 1])
        length = np.hypot(s[:, 2] - s[:, 0], dy)
        # Lines along the road meet near the vanishing point at the horizon.
        at_horizon = s[:, 0] + slope * (self.horizon * h - s[:, 1])
        ok = np.abs(at_horizon - w / 2) < 0.2 * w
        s, slope, bottom, length = s[ok], slope[ok], bottom[ok], length[ok]
        lanes = []
        left = np.ones(len(s), bool)
        while left.any() and len(lanes) < 2 * self.max_lanes:
            support = np.array([(length * left * (np.abs(bottom - b) < 0.05 * w)).sum()
                                for b in bottom[left]])
            b = bottom[left][support.argmax()]
            group = left & (np.abs(bottom - b) < 0.05 * w)
            left &= np.abs(bottom - b) >= 0.08 * w
            if group.sum() < self.min_points:
                continue
            t = np.linspace(0, 1, 10)[:, None]
            g = s[group]
            x, y = (g[:, 0] + t * (g[:, 2] - g[:, 0])).ravel(), (g[:, 1] + t * (g[:, 3]
                                                                               - g[:, 1])).ravel()
            fit = np.polyfit(y, x, 2 if np.ptp(y) > 0.25 * h else 1)
            rows = np.arange(h - 1, y.min(), -max(2, h // 60))
            points = np.stack([np.polyval(fit, rows), rows], 1)
            points = points[(points[:, 0] >= 0) & (points[:, 0] < w)]
            if len(points) > 1:
                lanes.append(Lane(points, float(min(1.0, support.max() / (2 * h)))))
        return sorted(lanes, key=lambda lane: -lane.score)[:self.max_lanes]


# ------------------------------------------------------------------------ learned
@register('lane_detector', 'ultrafast')
class UltraFast:
    """Ultra Fast Lane Detection v2: classification per image row, very fast.

    weights: a checkpoint of the authors for CULane or TuSimple. average: also look at the
    features moved by one cell in each direction, as the authors do for their CULane scores.
    """

    MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

    def __init__(self, weights='ufld2_culane_r18.pth', horizon=None, average=False, half=True,
                 device=None):
        import torch

        from ..nn.lane_nets import load_ultrafast
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        net, self.culane = load_ultrafast(_path(weights))
        self.half = half and self.device != 'cpu'
        self.net = net.to(self.device)
        self.horizon, self.average = horizon, average
        self.size = (320, 1600) if self.culane else (320, 800)
        rows, cols = net.shapes[0][1], net.shapes[1][1]
        self.rows = (np.linspace(0.42, 1, rows) if self.culane
                     else np.linspace(160, 710, rows) / 720)
        self.cols, self.top = np.linspace(0, 1, cols), 0.4 if self.culane else 0.2

    def _forward(self, x):
        t = self.torch
        with t.inference_mode(), t.autocast('cuda', t.float16, enabled=self.half):
            if not self.average:
                return [o.float() for o in self.net(x)]
            from ..nn.lane_nets import _resnet_features
            f = self.net.pool(_resnet_features(self.net.model, x)[-1])
            left, right, up, down = (t.empty_like(f) for _ in range(4))
            left[..., :-1], left[..., -1] = f[..., 1:], f.mean(-1)
            right[..., 1:], right[..., 0] = f[..., :-1], f.mean(-1)
            up[:, :, :-1], up[:, :, -1] = f[:, :, 1:], f.mean(-2)
            down[:, :, 1:], down[:, :, 0] = f[:, :, :-1], f.mean(-2)
            out = self.net.cls(t.cat([f, left, right, up, down]).flatten(1))
            parts = out.float().split([int(np.prod(s)) for s in self.net.shapes], 1)
            return [p.reshape(-1, *s) for p, s in zip(parts, self.net.shapes)]

    def _locate(self, score, present):
        """Position 0..1 of each lane at each anchor, from the best cell and its neighbours."""
        t, n = self.torch, score.shape[1]
        best = score.argmax(1, keepdim=True)
        near = (best + t.arange(-1, 2, device=score.device)[None, :, None, None])
        ok = (near >= 0) & (near < n)
        value = score.gather(1, near.clamp(0, n - 1)).masked_fill(~ok, -1e9)
        where = ((value.softmax(1) * near).sum(1) + 0.5) / (n - 1)
        p = present.softmax(1)[:, 1]
        return where.cpu().numpy(), (p > 0.5).cpu().numpy(), p.cpu().numpy()

    def detect(self, image):
        t = self.torch
        view = View.of(image.shape, self.horizon, CULANE if self.culane else TUSIMPLE)
        x = (view.cut(image, self.top, self.size) / 255.0 - self.MEAN) / self.STD
        x = t.from_numpy(x.astype(np.float32)).permute(2, 0, 1)[None].to(self.device)
        row, col, row_on, col_on = self._forward(x)
        lanes = []
        # The two lines beside the car are found by row, the flatter outer ones by column.
        for score, present, anchors, wanted, share, by_row in (
                (row, row_on, self.rows, (1, 2), 2, True),
                (col, col_on, self.cols, (0, 3), 4, False)):
            where, on, p = self._locate(score, present)
            if self.average:
                pick = (0, 1, 2) if by_row else (0, 3, 4)
                step = np.array([0, 1, -1]) * (1 / 25 if by_row else 32 / 534)
                where, votes = where[list(pick)] + step[:, None, None], on[list(pick)]
                first, count = on[0], votes.sum(0)
                where = (where * votes).sum(0) / np.maximum(count, 1)
                on = count >= 2
            else:
                where, on, first = where[0], on[0], on[0]
            for k in wanted:
                need = len(anchors) / share
                if first[:, k].sum() <= need or on[:, k].sum() < need:
                    continue
                a, b = anchors[on[:, k]], where[on[:, k], k]
                points = view.pixels(b, a) if by_row else view.pixels(a, b)
                if len(points) > 1:
                    if points[0, 1] < points[-1, 1]:       # start at the end near the car
                        points = points[::-1]
                    lanes.append(Lane(points, float(p[0, on[:, k], k].mean())))
        return lanes


@register('lane_detector', 'clrnet')
class ClrNet:
    """CLRNet or CLRerNet: refines candidate lines, more accurate. The checkpoint tells which.

    top: the part of the training images above this height was cut off (0.458 for CULane).
    weights ending in .engine run with TensorRT, without PyTorch; see nn/export.py.
    """

    def __init__(self, weights='clrernet_culane_dla34_ema.pth', horizon=None, threshold=0.43,
                 max_lanes=4, tusimple=False, half=True, device=None):
        path = _path(weights)
        self.forward = (self._tensorrt(path) if path.endswith('.engine')
                        else self._torch(path, half, device))
        self.horizon, self.threshold, self.max_lanes = horizon, threshold, max_lanes
        self.like, self.top = (TUSIMPLE, 160 / 720) if tusimple else (CULANE, 270 / 590)

    @staticmethod
    def _torch(path, half, device):
        import torch

        from ..nn.lane_nets import load_clrnet
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        net = load_clrnet(path).to(device)

        def forward(x):
            with torch.inference_mode(), torch.autocast('cuda', torch.float16,
                                                        enabled=half and device != 'cpu'):
                return net(torch.from_numpy(x).to(device))[0].float().cpu().numpy()
        return forward

    @staticmethod
    def _tensorrt(path):
        from ..nn.trt import Engine
        engine = Engine(path)
        return lambda x: engine.run(image=x)[0][0]

    @staticmethod
    def suppress(start, length, xs, limit=50 / 799, most=4):
        """Keep the best lines; drop those closer than `limit` on average to a better one.
        The input is sorted by score."""
        n = xs.shape[1]
        first = (start * (n - 1) + 0.5).astype(int)
        last = np.trunc(first + length * (n - 1) - 0.5 - (length * (n - 1) < 1)).astype(int)
        keep = []
        for i in range(len(xs)):
            for j in keep:
                a, b = max(first[i], first[j]), min(last[i], last[j], n - 1)
                if b >= a and np.abs(xs[i, a:b + 1] - xs[j, a:b + 1]).mean() < limit:
                    break
            else:
                keep.append(i)
                if len(keep) == most:
                    break
        return keep

    def detect(self, image):
        view = View.of(image.shape, self.horizon, self.like)
        x = view.cut(image, self.top, (320, 800))[..., ::-1].astype(np.float32) / 255    # BGR
        out = self.forward(np.ascontiguousarray(x.transpose(2, 0, 1))[None])
        out = out[out[:, 0] >= self.threshold]
        out = out[np.argsort(-out[:, 0], kind='stable')]
        score, start, length, xs = out[:, 0], out[:, 1], out[:, 2], out[:, 3:]
        ys, lanes = np.linspace(1, 0, xs.shape[1]), []
        for i in self.suppress(start, length, xs, most=self.max_lanes):
            n = xs.shape[1] - 1
            first = int(np.clip(round(float(start[i] * n)), 0, n))
            last = min(first + int(round(float(length[i] * n))) - 1, n)
            # Continue the line to the bottom of the image while it stays inside.
            while first > 0 and 0 <= xs[i, first - 1] <= 1:
                first -= 1
            rows = np.arange(first, last + 1)
            rows = rows[xs[i, rows] >= 0]
            if len(rows) > 1:
                y = self.top + ys[rows] * (1 - self.top)
                lanes.append(Lane(view.pixels(xs[i, rows], y), float(score[i])))
        return lanes


@register('lane_detector', 'yolopv2')
class YoloPv2:
    """YOLOPv2 (Han et al., 2022): one network for lane markings, drivable area and vehicles.

    It marks pixels; `detect` turns connected ones into lines. After each call, `drivable` holds
    the drivable area [H, W] and `marking` the lane pixels.
    """

    SIZE = (384, 640)

    def __init__(self, weights='yolopv2.pt', threshold=0.5, max_lanes=6, min_height=0.05,
                 half=True, device=None):
        import torch
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.half = half and self.device != 'cpu'
        self.net = torch.jit.load(_path(weights), map_location=self.device).eval()
        if self.half:
            self.net.half()
        self.threshold, self.max_lanes, self.min_height = threshold, max_lanes, min_height
        self.drivable = self.marking = None

    def detect(self, image):
        import cv2
        t = self.torch
        h, w = image.shape[:2]
        H, W = self.SIZE
        r = min(H / h, W / w)
        nh, nw = round(h * r), round(w * r)
        y0, x0 = (H - nh) // 2, (W - nw) // 2
        box = np.full((H, W, 3), 114, np.uint8)
        box[y0:y0 + nh, x0:x0 + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = t.from_numpy(box).to(self.device).permute(2, 0, 1)[None]
        x = (x.half() if self.half else x.float()) / 255
        with t.inference_mode():
            _, area, line = self.net(x)
        part = (slice(y0, y0 + nh), slice(x0, x0 + nw))
        area = area[0].argmax(0)[part].byte().cpu().numpy()
        line = (line[0, 0][part] > self.threshold).byte().cpu().numpy()
        self.drivable, self.marking = (cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                       for m in (area, line))
        return trace(line, w / nw, h / nh, self.max_lanes, self.min_height)


def trace(mask, sx, sy, max_lanes, min_height):
    """Follow the markings from the bottom row upwards, joining the dashes of a line."""
    rows = {}
    for y in range(mask.shape[0]):
        edge = np.flatnonzero(np.diff(np.r_[0, mask[y], 0]))
        rows[y] = [(a + b - 1) / 2 for a, b in zip(edge[::2], edge[1::2])]
    tracks = []
    for y in range(mask.shape[0] - 1, -1, -1):
        for x in rows[y]:
            best = None
            for tr in tracks:
                gap = tr[-1][1] - y
                if not 0 < gap <= 0.12 * mask.shape[0]:
                    continue
                far = tr[-min(len(tr), 12)]                          # direction of recent points
                rise = max(far[1] - tr[-1][1], 1)
                guess = tr[-1][0] + (tr[-1][0] - far[0]) / rise * gap
                d = abs(guess - x)
                if d < 6 + 0.5 * gap and (best is None or d < best[0]):
                    best = d, tr
            if best:
                best[1].append((x, y))
            else:
                tracks.append([(x, y)])
    tracks = [np.array(tr) for tr in tracks if tr[0][1] - tr[-1][1] > min_height * mask.shape[0]]
    tracks.sort(key=len, reverse=True)
    scale = np.array([sx, sy])
    return [Lane((tr + 0.5) * scale - 0.5) for tr in tracks[:max_lanes]]


# ------------------------------------------------------------------------ to the road
def to_ground(points, K, cam_to_car, ground=0.0, max_range=60.0):
    """Pixels -> points on the flat road (z = ground) in the frame of the car. Pixels above the
    horizon or too far away are dropped."""
    p = np.c_[points, np.ones(len(points))]
    ray = p @ np.linalg.inv(K).T @ cam_to_car[:3, :3].T
    down = ray[:, 2] < -1e-3
    scale = (ground - cam_to_car[2, 3]) / np.where(down, ray[:, 2], -1.0)
    out = cam_to_car[:3, 3] + ray * scale[:, None]
    return out[down & (np.linalg.norm(out[:, :2] - cam_to_car[:2, 3], axis=1) < max_range)]


def centre_line(lines, step=1.0, width=(2.4, 5.0)):
    """The middle between the nearest line on the left and on the right, as [N, 2] points ahead of
    the car, or None. If only one side is visible, or both are too close or too far apart to be one
    lane, no path is better than a wrong one."""
    left = right = None
    for p in lines:
        p = p[np.argsort(p[:, 0])]
        if p[0, 0] > 15 or p[-1, 0] - p[0, 0] < 5:
            continue
        side = np.interp(max(8.0, p[0, 0]), p[:, 0], p[:, 1])
        if side > 0 and (left is None or side < left[0]):
            left = side, p
        elif side <= 0 and (right is None or side > right[0]):
            right = side, p
    if left is None or right is None:
        return None
    start = max(left[1][0, 0], right[1][0, 0])
    x = np.arange(start, min(left[1][-1, 0], right[1][-1, 0]), step)
    if len(x) < 5:
        return None
    a, b = (np.interp(x, p[:, 0], p[:, 1]) for p in (left[1], right[1]))
    if not width[0] < np.median(a - b) < width[1]:
        return None
    fit = np.polyfit(x, (a + b) / 2, 2)
    return np.stack([x, np.polyval(fit, x)], 1)
