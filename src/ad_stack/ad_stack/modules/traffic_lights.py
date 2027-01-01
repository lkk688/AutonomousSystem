"""Traffic lights in a camera image.

light_classifier: classify(crops) -> [(state, score)], a crop is [H, W, 3] RGB and shows one light with a
                  margin of MARGIN; states are red, yellow, green and unknown
camera_detector:  detectors for the lights themselves, see camera.py for the interface

`lights` in a stack chooses who reports the lights to the decision module: simulator, or camera (LightReader).
With a map, the reader knows where to look and which light is which.
"""
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..external import build_detector, expand
from ..registry import build, register
from .camera import Detection2D

STATES = ('red', 'yellow', 'green', 'unknown')
MARGIN = 0.15                      # of the longer side, around a light


@dataclass
class Reading:
    name: str                      # '' if it is not known which light this is
    box: np.ndarray                # x1, y1, x2, y2 in pixels
    state: str
    score: float
    expected: np.ndarray = field(default=None)       # where the map says it is


def onnx_net(path):
    """A function: input array -> first output. OpenCV is enough for simple networks."""
    try:
        import onnxruntime as ort
    except ImportError:
        net = cv2.dnn.readNetFromONNX(path)

        def run(x):
            net.setInput(x)
            return net.forward()
        return run
    options = ort.SessionOptions()
    options.log_severity_level = 3
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        try:
            import torch  # noqa: F401  (brings the CUDA libraries)
        except ImportError:
            pass
    wanted = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider')
              if p in ort.get_available_providers()]
    session = ort.InferenceSession(path, options, providers=wanted)
    name = session.get_inputs()[0].name
    return lambda x: session.run(None, {name: x})[0]


def crop(image, box, margin=MARGIN):
    """Cut out a box with some margin. Parts outside of the image are black."""
    x1, y1, x2, y2 = np.asarray(box, float)
    m = margin * max(x2 - x1, y2 - y1)
    x1, y1 = int(np.floor(x1 - m)), int(np.floor(y1 - m))
    x2, y2 = max(x1 + 1, int(np.ceil(x2 + m))), max(y1 + 1, int(np.ceil(y2 + m)))
    h, w = image.shape[:2]
    out = np.zeros((y2 - y1, x2 - x1, 3), np.uint8)
    a, b, c, d = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if a < c and b < d:
        out[b - y1:d - y1, a - x1:c - x1] = image[b:d, a:c]
    return out


def square(image, size):
    """Resize without changing the shape: the rest is black."""
    h, w = image.shape[:2]
    k = size / max(h, w)
    small = cv2.resize(image, (max(1, round(w * k)), max(1, round(h * k))),
                       interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size, size, 3), np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


@register('light_classifier', 'colour')
class ColourThreshold:
    """Counts bright pixels of each colour. No training, but street lamps and brake lights fool it."""

    def __init__(self, saturation=90, brightness=110, min_share=0.01):
        self.low = np.array([0, saturation, brightness], np.uint8)
        self.min_share = min_share

    def classify(self, crops):
        out = []
        for c in crops:
            hsv = cv2.cvtColor(c, cv2.COLOR_RGB2HSV)
            hue, lit = hsv[..., 0], (hsv >= self.low).all(-1)
            weight = hsv[..., 2] / 255.0 * lit
            total = np.array([weight[(hue < 11) | (hue > 168)].sum(), weight[(hue > 14) & (hue < 34)].sum(),
                              weight[(hue > 42) & (hue < 98)].sum()])
            k = int(total.argmax())
            if total[k] < max(1.0, self.min_share * hue.size):
                out.append(('unknown', 0.0))
            else:
                out.append((STATES[k], float(total[k] / total.sum())))
        return out


def _probabilities(scores):
    if scores.min() >= 0 and np.allclose(scores.sum(-1), 1, atol=1e-3):
        return scores
    e = np.exp(scores - scores.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@register('light_classifier', 'autoware')
class AutowareClassifier:
    """MobileNetV2 of Autoware (Apache 2.0), trained with lights in Japan. Arrows are ignored here.

    Lights in Japan lie on their side, with red on the right. Upright ones are turned to look like that; if
    not, every fourth green light passes for red.
    """

    LABELS = ('green', 'left,red', 'left,red,straight', 'red', 'red,right', 'red,straight', 'unknown',
              'yellow', 'red,up_left', 'red,right,straight', 'red,up_right')
    MEAN, STD = np.array([123.675, 116.28, 103.53]), np.array([58.395, 57.12, 57.375])

    def __init__(self, model):
        self.net = onnx_net(model)
        self.column = np.array([next(i for i, s in enumerate(STATES) if s in label.split(','))
                                for label in self.LABELS])

    def classify(self, crops):
        out = []
        for c in crops:
            m = int(round(max(c.shape) * MARGIN / (1 + 2 * MARGIN)))         # without the margin
            c = c[m:-m, m:-m] if 0 < 2 * m < min(c.shape[:2]) - 1 else c
            if c.shape[0] > c.shape[1]:
                c = cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE)
            x = (cv2.resize(c, (224, 224)) - self.MEAN) / self.STD
            p = _probabilities(self.net(x.transpose(2, 0, 1)[None].astype(np.float32)))[0]
            p = np.bincount(self.column, p, 4)
            out.append((STATES[p.argmax()], float(p.max())))
        return out


@register('light_classifier', 'cnn')
class SmallCnn:
    """The network of nn/train_light_classifier.py: 32 x 32 pixels, four states."""

    def __init__(self, model):
        self.net = onnx_net(model)

    def classify(self, crops):
        if not len(crops):
            return []
        x = np.stack([square(c, 32) for c in crops]).transpose(0, 3, 1, 2).astype(np.float32) / 255
        p = np.concatenate([_probabilities(self.net(x[i:i + 1])) for i in range(len(x))])
        return [(STATES[k], float(v)) for k, v in zip(p.argmax(1), p.max(1))]


def tiles(height, width, size, overlap=64):
    """Corners of squares that cover an image."""
    def starts(n):
        if n <= size:
            return [0]
        count = int(np.ceil((n - size) / (size - overlap))) + 1
        return np.linspace(0, n - size, count).astype(int).tolist()
    return [(x, y) for y in starts(height) for x in starts(width)]


def suppress(boxes, scores, overlap=0.5):
    """Indices of the boxes to keep, best first."""
    order, keep = np.argsort(-scores), []
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    while len(order):
        i, order = order[0], order[1:]
        keep.append(i)
        side = np.minimum(boxes[i, 2:], boxes[order, 2:]) - np.maximum(boxes[i, :2], boxes[order, :2])
        shared = np.prod(np.maximum(side, 0), axis=1)
        order = order[shared < overlap * np.minimum(area[i], area[order])]
    return keep


@register('camera_detector', 'autoware_lights')
class AutowareLights:
    """YOLOX-s of Autoware (Apache 2.0). It was made for small parts of an image, so a larger image is cut
    into tiles of 416 x 416 pixels."""

    SIZE = 416

    def __init__(self, model, threshold=0.3, pedestrian=False):
        self.net, self.threshold, self.pedestrian = onnx_net(model), threshold, pedestrian
        grid = []
        for stride in (8, 16, 32):
            n = self.SIZE // stride
            y, x = np.mgrid[:n, :n]
            grid.append(np.c_[x.ravel(), y.ravel(), np.full(n * n, stride)])
        self.grid = np.concatenate(grid).astype(float)

    def detect(self, image):
        boxes, scores = [np.zeros((0, 4))], [np.zeros(0)]
        for x0, y0 in tiles(*image.shape[:2], self.SIZE):
            part = image[y0:y0 + self.SIZE, x0:x0 + self.SIZE, ::-1]            # BGR, 0 .. 255
            x = np.full((1, 3, self.SIZE, self.SIZE), 114, np.float32)
            x[0, :, :part.shape[0], :part.shape[1]] = part.transpose(2, 0, 1)
            r = self.net(x)[0]
            middle = (r[:, :2] + self.grid[:, :2]) * self.grid[:, 2:]
            half = np.exp(r[:, 2:4]) * self.grid[:, 2:] / 2
            classes = r[:, 5:]                                   # background, for cars, for pedestrians
            score = r[:, 4] * classes.max(1)
            kind = classes.argmax(1)
            good = (score > self.threshold) & ((kind == 1) | (self.pedestrian & (kind == 2)))
            boxes.append(np.c_[middle - half, middle + half][good] + [x0, y0, x0, y0])
            scores.append(score[good])
        boxes, scores = np.concatenate(boxes), np.concatenate(scores)
        return [Detection2D('light', float(scores[i]), boxes[i]) for i in suppress(boxes, scores)]


@register('camera_detector', 'lamps')
class GlowingLamps:
    """Round glowing spots of the right colours, as before neural networks. Assumes upright lights with red on
    top, and finds many other things that glow: use it with a map."""

    def __init__(self, saturation=110, brightness=130, min_size=3, max_size=60):
        self.low, self.sizes = (saturation, brightness), (min_size, max_size)

    def detect(self, image):
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hue, out = hsv[..., 0], []
        lit = (hsv[..., 1] >= self.low[0]) & (hsv[..., 2] >= self.low[1])
        for place, mask in ((-1, (hue < 11) | (hue > 168)), (0, (hue > 14) & (hue < 34)),
                            (1, (hue > 42) & (hue < 98))):
            n, _, stats, middle = cv2.connectedComponentsWithStats((mask & lit).astype(np.uint8))
            for (x, y, w, h, area), (u, v) in zip(stats[1:], middle[1:]):
                size = (w + h) / 2
                if not self.sizes[0] <= size <= self.sizes[1] or max(w, h) > 1.6 * min(w, h) + 1:
                    continue
                if area < 0.5 * w * h:                       # a disc fills 0.79 of its square
                    continue
                v = v - place * 1.25 * size                  # the middle of the housing
                half = np.array([0.7, 1.9]) * size
                out.append(Detection2D('light', float(area / (w * h)), np.r_[[u, v] - half, [u, v] + half]))
        return out


def project(heads, K, cam_from_map, shape, reach=100.0, min_height=6.0):
    """[(head, box, distance)] for the heads that a camera can see."""
    out = []
    for h in heads:
        p = cam_from_map[:3, :3] @ h.position + cam_from_map[:3, 3]
        shines = cam_from_map[:3, :3] @ [np.cos(h.yaw), np.sin(h.yaw), 0]
        away = np.linalg.norm(p)
        if p[2] < 2 or away > reach or shines @ p > -0.5 * away:          # seen from the side or behind
            continue
        u, v = (K[:2, :2] @ p[:2]) / p[2] + K[:2, 2]
        w, t = h.size[0] * K[0, 0] / p[2], h.size[1] * K[1, 1] / p[2]
        if 0 <= u < shape[1] and 0 <= v < shape[0] and t >= min_height:
            out.append((h, np.array([u - w / 2, v - t / 2, u + w / 2, v + t / 2]), away))
    return out


def match(expected, found, gate):
    """Pairs (i, j) of boxes by the distance of their middles. What is wrong with the pose or the map moves
    all lights alike, so their common offset is found first."""
    if not len(expected) or not len(found):
        return []
    a, b = ((np.asarray(v)[:, :2] + np.asarray(v)[:, 2:]) / 2 for v in (expected, found))
    ha, hb = (np.asarray(v)[:, 3] - np.asarray(v)[:, 1] for v in (expected, found))
    gate = np.broadcast_to(np.asarray(gate, float), len(a))
    alike = np.abs(np.log(np.maximum(hb, 1)[None] / np.maximum(ha, 1)[:, None])) < 0.9    # in size
    best, answer = np.inf, []
    for shift in np.concatenate([np.zeros((1, 2)), (b[None] - a[:, None]).reshape(-1, 2)]):
        if np.linalg.norm(shift) > gate.max():
            continue
        d = np.linalg.norm(a[:, None] + shift - b[None], axis=-1) / gate[:, None]
        d = np.where(alike & (d < 0.6), d, 2.0)
        rows, cols = linear_sum_assignment(d)
        cost = d[rows, cols].sum() + 2.0 * abs(len(a) - len(rows)) + 0.3 * np.linalg.norm(shift) / gate.max()
        if cost < best - 1e-9:
            best, answer = cost, [(i, j) for i, j in zip(rows, cols) if d[i, j] < 1]
    return answer


class Memory:
    """The state of each light from the readings of the last moments; a single wrong one changes nothing."""

    def __init__(self, window=0.5, hold=1.0):
        self.window, self.hold, self.seen = window, hold, {}

    def update(self, t, readings):
        for r in readings:
            if r.name and r.state != 'unknown':
                self.seen.setdefault(r.name, deque()).append((t, r.state, r.score))
        out = {}
        for name, past in list(self.seen.items()):
            while past and (past[0][0] < t - self.hold or past[0][0] > t):
                past.popleft()
            if not past:
                del self.seen[name]
                continue
            newest = past[-1][0]
            votes = {}
            for when, state, score in past:
                if when >= newest - self.window:
                    votes[state] = votes.get(state, 0.0) + score
            # If in doubt, the one that asks for more care
            out[name] = max(votes, key=lambda s: (round(votes[s], 3), -STATES.index(s)))
        return out


@register('lights', 'simulator')
class FromSimulator:
    """The simulator tells the colours. In ROS: whoever publishes traffic_lights."""


@register('lights', 'camera')
class LightReader:
    """image -> readings and the state of every light, named as in the map.

    detector: a camera_detector, or 'map' to trust the projected position
    gate:     how far a light may be from where the map says, as an angle in rad
    zoom:     with a map, the detector only gets the part of the image around the expected positions, at
              least this many pixels wide
    """

    def __init__(self, detector='map', classifier='colour', plugins=(), gate=0.03, min_score=0.3, zoom=416,
                 window=0.5, hold=1.0, reach=80.0):
        self.detector = None if detector == 'map' else build_detector('camera_detector', detector, plugins)
        self.classifier = build('light_classifier', expand(classifier))
        self.gate, self.min_score, self.zoom, self.reach = gate, min_score, zoom, reach
        self.memory = Memory(window, hold)

    def read(self, t, image, heads=None, K=None, cam_from_map=None):
        """Without heads, all lights in the image are read, but they have no name."""
        seen = None if heads is None else project(heads, K, cam_from_map, image.shape, self.reach)
        readings = self._find(image, seen, K)
        answers = self.classifier.classify([crop(image, r.box) for r in readings])
        for r, (state, score) in zip(readings, answers):
            r.state, r.score = (state, score) if score >= self.min_score else ('unknown', score)
        return readings, self.memory.update(t, readings)

    def _find(self, image, seen, K):
        if seen is None:
            if self.detector is None:
                raise ValueError('Without a map, choose a detector for the lights')
            return [Reading('', d.box, 'unknown', 0.0) for d in self.detector.detect(image)]
        if self.detector is None:
            slack = self.gate / 3 * K[0, 0]                # the pose is never exact
            return [Reading(h.name, box + np.array([-1, -1, 1, 1]) * slack, 'unknown', 0.0, box)
                    for h, box, _ in seen]
        if not seen:
            return []
        expected = np.array([box for _, box, _ in seen])
        gate = self.gate * K[0, 0] + 1.5 * (expected[:, 3] - expected[:, 1])
        found = self._look_near(image, expected, gate.max())
        return [Reading(seen[i][0].name, found[j], 'unknown', 0.0, expected[i])
                for i, j in match(expected, found, gate)]

    def _look_near(self, image, expected, gate):
        """Detections in one window around all expected lights, or in the whole image if that is as large."""
        h, w = image.shape[:2]
        low, high = expected[:, :2].min(0) - gate, expected[:, 2:].max(0) + gate
        side = max(self.zoom, *(high - low)) if self.zoom else np.inf
        if side >= max(h, w):
            dets, offset = self.detector.detect(image), (0, 0)
        else:
            side = int(side)
            x = int(np.clip((low[0] + high[0] - side) / 2, 0, max(0, w - side)))
            y = int(np.clip((low[1] + high[1] - side) / 2, 0, max(0, h - side)))
            dets, offset = self.detector.detect(np.ascontiguousarray(image[y:y + side, x:x + side])), (x, y)
        return np.array([d.box + np.tile(offset, 2) for d in dets]).reshape(-1, 4)
