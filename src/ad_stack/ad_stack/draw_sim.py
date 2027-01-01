"""Videos of closed-loop drives recorded by sim_driver: the six virtual cameras with boxes and the plan, and a
bird's-eye view.

  python3 -m ad_stack.draw_sim <folder of one scene> <out.mp4>
"""
import glob
import sys

import numpy as np

from . import se3
from .modules.surround import CAMERAS, CLASSES
from .sim_driver import LIDAR_TO_EGO

LAYOUT = ((2, 0, 1), (4, 3, 5))                                # as sim_driver stores the images
COLORS = {'car': (80, 200, 255), 'pedestrian': (255, 90, 160), 'bicycle': (255, 170, 60),
          'motorcycle': (255, 170, 60)}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def box_corners(b):
    """Corners [8, 3] in the vehicle frame of a box x, y, z, length, width, height, yaw in the LiDAR frame."""
    x, y = np.array([1, 1, -1, -1]) * b[3] / 2, np.array([1, -1, -1, 1]) * b[4] / 2
    c, s = np.cos(b[6]), np.sin(b[6])
    flat = np.c_[c * x - s * y, s * x + c * y]
    p = np.concatenate([np.c_[flat, np.full(4, h * b[5] / 2)] for h in (-1, 1)]) + b[:3]
    return p @ LIDAR_TO_EGO[:3, :3].T + LIDAR_TO_EGO[:3, 3]


def draw(d, min_score=0.3, height=900):
    """One recorded step -> RGB picture."""
    import cv2
    img = cv2.imdecode(d['jpeg'], cv2.IMREAD_COLOR)[..., ::-1].copy()
    h, w = img.shape[0] // 2, img.shape[1] // 3
    keep = d['scores'] > min_score
    boxes = [(box_corners(b), COLORS.get(CLASSES[int(k)], (120, 255, 120)))
             for b, k in zip(d['boxes'][keep], d['labels'][keep])]
    plan = np.r_[[[0.0, 0.0]], d['plan']]
    for row, cams in enumerate(LAYOUT):
        for col, c in enumerate(cams):
            view = img[row * h:(row + 1) * h, col * w:(col + 1) * w]
            T, K = se3.inv(d['cam_to_ego'][c]), d['intrinsics'][c]

            def lines(points, pairs, color, width, view=view, T=T, K=K):
                q = points @ T[:3, :3].T + T[:3, 3]
                for a, b in pairs:
                    if q[a, 2] > 0.5 and q[b, 2] > 0.5:
                        u = [(K @ q[i] / q[i, 2])[:2] for i in (a, b)]
                        if np.abs(u).max() < 5000:
                            cv2.line(view, *(tuple(int(v) for v in p) for p in u), color, width, cv2.LINE_AA)
            for corners, color in boxes:
                lines(corners, EDGES, color, 2)
            ground = np.c_[plan, np.zeros(len(plan))]
            lines(ground, [(i, i + 1) for i in range(len(plan) - 1)], (40, 255, 230), 4)
            cv2.putText(view, CAMERAS[c][4:], (10, 24), 0, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    bev, scale = np.full((2 * h, h, 3), 28, np.uint8), 2 * h / 90            # 70 m ahead, 20 m behind

    def at(p):
        return np.stack([h / 2 - p[:, 1] * scale, 70 * scale - p[:, 0] * scale], -1).astype(int)
    route = d['route'][np.isfinite(d['route']).all(1)]
    cv2.polylines(bev, [at(route)], False, (90, 90, 100), 8, cv2.LINE_AA)
    for corners, color in boxes:
        cv2.polylines(bev, [at(corners[:4])], True, color, 2, cv2.LINE_AA)
    cv2.polylines(bev, [at(plan)], False, (40, 255, 230), 3, cv2.LINE_AA)
    cv2.rectangle(bev, *(tuple(int(v) for v in at(np.array([p]))[0]) for p in ((3.7, 1.0), (-1.0, -1.0))),
                  (255, 255, 255), 2)
    out = np.concatenate([img, bev], 1)
    cv2.putText(out, f'{float(d["speed"]):.1f} m/s   {d["note"]}', (12, 2 * h - 14), 0, 0.7, (255, 255, 120), 2,
                cv2.LINE_AA)
    return cv2.resize(out, (int(out.shape[1] * height / out.shape[0]) // 2 * 2, height),
                      interpolation=cv2.INTER_AREA)


def main():
    import cv2
    files, video = sorted(glob.glob(f'{sys.argv[1]}/*.npz')), None
    if not files:
        raise SystemExit(f'No recorded steps in {sys.argv[1]}')
    for f in files:
        picture = draw(np.load(f))
        if video is None:
            video = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*'mp4v'), 10, picture.shape[1::-1])
        video.write(picture[..., ::-1])
    video.release()
    print(f'{len(files)} steps -> {sys.argv[2]}')


if __name__ == '__main__':
    main()
