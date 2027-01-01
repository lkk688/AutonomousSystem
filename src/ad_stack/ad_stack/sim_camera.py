"""A very simple front camera for the built-in simulator: sky, road, boxes for the other road users, and traffic
lights with glowing lamps. Good enough to test everything that comes after the detector; for networks use real
images.
"""
import cv2
import numpy as np

from .modules.traffic_lights import project
from .se3 import from_rpy, inv, make

WIDTH, HEIGHT, FOCAL = 1280, 720, 1000.0
K = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]])
# Behind the windscreen, looking ahead: x right, y down, z forward.
MOUNT = make(np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float), [1.8, 0.0, 1.5])
LAMPS = {'red': (255, 45, 35), 'yellow': (255, 200, 30), 'green': (40, 255, 150)}


def _polygon(image, points, color):
    """points [N, 3] in the camera; those behind it are cut off at 0.5 m."""
    p = points.copy()
    if (p[:, 2] < 0.5).all():
        return
    p[:, 2] = np.maximum(p[:, 2], 0.5)
    uv = np.clip(p[:, :2] * FOCAL / p[:, 2:] + K[:2, 2], -4000, 4000)
    cv2.fillConvexPoly(image, cv2.convexHull(np.round(uv).astype(np.int32)), color, cv2.LINE_AA)


def camera_image(sim):
    """(image [H, W, 3] RGB, K, pose of the camera on the car)"""
    ego = sim.ego
    cam = inv(from_rpy(ego.x, ego.y, 0, 0, 0, np.degrees(ego.yaw)) @ MOUNT)
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    image[:HEIGHT // 2] = np.linspace((120, 160, 205), (190, 205, 220), HEIGHT // 2)[:, None]
    image[HEIGHT // 2:] = (96, 98, 100)
    for lane in sim.map.lanes.values() if sim.map else ():
        for side in (-1, 1):
            at = lane.path.xy[::8]
            yaw = lane.path.yaw[::8]
            edge = at + side * lane.width / 2 * np.c_[-np.sin(yaw), np.cos(yaw)]
            p = np.c_[edge, np.zeros(len(edge))] @ cam[:3, :3].T + cam[:3, 3]
            for a, b in zip(p, p[1:]):
                if min(a[2], b[2]) > 1 and max(a[2], b[2]) < 90:
                    u, v = (np.round(q[:2] * FOCAL / q[2] + K[:2, 2]).astype(int).tolist() for q in (a, b))
                    if max(map(abs, u + v)) < 20000:
                        cv2.line(image, u, v, (205, 205, 200), max(1, round(120 / a[2])), cv2.LINE_AA)
    for b in sorted(sim.boxes(), key=lambda b: -np.hypot(b.x - ego.x, b.y - ego.y)):
        c = b.corners()
        p = np.concatenate([np.c_[c, np.full(len(c), z)] for z in (0.2, b.height)])
        p = p @ cam[:3, :3].T + cam[:3, 3]
        if p[:, 2].max() > 1:
            _polygon(image, p, (70, 78, 92))
            for corner in c[np.argsort((c - [b.x, b.y]) @ [np.cos(b.yaw), np.sin(b.yaw)])[:2]]:
                q = cam[:3, :3] @ [*corner, 0.9] + cam[:3, 3]      # its rear lights, also red
                if q[2] > 1 and b.length > 2:
                    u, v = np.round(np.clip(q[:2] * FOCAL / q[2] + K[:2, 2], -9000, 9000)).astype(int).tolist()
                    cv2.circle(image, (u, v), max(1, round(90 / q[2])), (215, 30, 30), -1, cv2.LINE_AA)
    signals = sim.signals()
    for head, box, _ in sorted(project(sim.map.heads() if sim.map else (), K, cam, image.shape, 150, 2),
                               key=lambda v: -v[2]):
        x1, y1, x2, y2 = box
        # OpenCV draws with 1/16 pixel, so that lights far away do not jump
        cv2.rectangle(image, *(tuple(np.round(np.array(p) * 16).astype(int).tolist())
                               for p in ((x1, y1), (x2, y2))), (22, 24, 22), -1, cv2.LINE_AA, 4)
        for i, (state, color) in enumerate(LAMPS.items()):
            middle = ((x1 + x2) / 2, y1 + (i + 0.5) * (y2 - y1) / 3)
            color = color if signals[head.name] == state else tuple(c // 6 for c in color)
            cv2.circle(image, tuple(np.round(np.array(middle) * 16).astype(int).tolist()),
                       max(8, round((x2 - x1) * 0.36 * 16)), color, -1, cv2.LINE_AA, 4)
    noise = sim.rng_image.integers(-6, 7, (HEIGHT // 2, WIDTH // 2, 1), dtype=np.int16)
    noise = np.repeat(np.repeat(noise, 2, 0), 2, 1)
    return np.clip(image + noise, 0, 255).astype(np.uint8), K, MOUNT
