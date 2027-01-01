"""Pictures for debugging: the station-time graph, and 3D boxes drawn into camera images."""
import cv2
import numpy as np

from . import se3

EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
WHITE, GREY = (235, 235, 235), (120, 120, 120)


def st_image(graph, speed=None, size=(420, 560), reach=60.0):
    """Station-time graph of the speed planner. Time runs to the right and distance along the path
    upwards. Red is blocked, orange is too close, and the blue line is the chosen plan."""
    h, w = size
    left, bottom, top, right = 52, 40, 26, 14
    times, station, penalty = graph['times'], graph['station'], graph['penalty']
    end, step = times[-1], times[1] - times[0]
    cols = np.clip((np.linspace(0, end, w - left - right) / step - 0.5).round(), 0,
                   len(times) - 1).astype(int)
    rows = np.searchsorted(station, np.linspace(reach, 0, h - top - bottom))
    cost = penalty[cols[:, None], np.minimum(rows, len(station) - 1)[None]].T
    near = np.clip(np.where(np.isfinite(cost), cost, 0) / 200.0, 0, 1)[..., None]
    area = (1 - near) * [38, 40, 46] + near * [225, 140, 30]
    area[~np.isfinite(cost)] = (190, 40, 40)
    out = np.full((h, w, 3), 22, np.uint8)
    out[top:h - bottom, left:w - right] = area

    def xy(t, s):
        return (int(left + t / end * (w - left - right)),
                int(h - bottom - s / reach * (h - top - bottom)))

    def write(text, where, color=WHITE, scale=0.42):
        cv2.putText(out, text, where, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    for t in range(0, int(end) + 1):
        cv2.line(out, xy(t, 0), xy(t, reach), (70, 72, 78), 1)
        write(f'{t}', (xy(t, 0)[0] - 4, h - bottom + 16))
    for s in range(0, int(reach) + 1, 10):
        cv2.line(out, xy(0, s), xy(end, s), (70, 72, 78), 1)
        write(f'{s}', (18, xy(0, s)[1] + 4))
    write('time [s]', (w // 2 - 20, h - 8))
    write('distance along the path [m]' + ('' if speed is None else f'     now {speed:.1f} m/s'), (8, 16))
    plan = graph['plan']
    if len(plan) > 1:
        cv2.polylines(out, [np.array([xy(t, min(s, reach)) for t, s in plan])], False,
                      (60, 190, 255), 3, cv2.LINE_AA)
    else:
        write('no safe plan: braking', (left + 12, top + 22), (255, 255, 255), 0.55)
    return out


def box_corners(centre, size, yaw):
    """[8, 3]: the lower four corners from front left clockwise, then the upper four."""
    x = np.array([1, 1, -1, -1] * 2) * size[0] / 2
    y = np.array([1, -1, -1, 1] * 2) * size[1] / 2
    z = np.repeat([-1, 1], 4) * size[2] / 2
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * x - s * y, s * x + c * y, z], 1) + centre


def draw_box(image, corners, K, T, color, text='', near=0.3, width=2):
    """Draw a 3D box in place. T: from the frame of the corners to the camera (z forward).
    The front of the object gets a cross. Returns False when nothing is visible."""
    p = se3.apply(T, corners)
    if (p[:, 2] < near).all():
        return False
    h, w = image.shape[:2]
    lines = []
    for a, b in EDGES + [(0, 5), (1, 4)]:
        a, b = p[a], p[b]
        if a[2] < near and b[2] < near:
            continue
        if min(a[2], b[2]) < near:                         # cut the edge at the image plane
            if a[2] < near:
                a, b = b, a
            b = a + (b - a) * (a[2] - near) / (a[2] - b[2])
        uv = np.stack([a, b]) @ K.T
        uv = np.clip(uv[:, :2] / uv[:, 2:], -1e5, 1e5).astype(int)
        inside, q0, q1 = cv2.clipLine((0, 0, w, h), tuple(map(int, uv[0])), tuple(map(int, uv[1])))
        if inside:
            lines.append((q0, q1))
    for q0, q1 in lines:
        cv2.line(image, q0, q1, color, width, cv2.LINE_AA)
    if text and lines:
        x, y = np.array(lines).reshape(-1, 2).min(0)
        for c, t in (((0, 0, 0), 3), (color, 1)):
            cv2.putText(image, text, (int(x), max(12, int(y) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c,
                        t, cv2.LINE_AA)
    return bool(lines)
