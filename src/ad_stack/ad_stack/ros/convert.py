"""Conversions between the ROS-free core types and ROS messages."""
import numpy as np
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
from nav_msgs.msg import Path as PathMsg
from rclpy.qos import QoSProfile
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import ColorRGBA
from tf2_ros import TransformBroadcaster
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from .. import se3
from ..road_map import side_lines, stop_line

COLORS = {'Car': (0.1, 0.8, 0.3), 'Pedestrian': (0.95, 0.3, 0.2), 'Cyclist': (0.2, 0.5, 1.0),
          'car': (0.1, 0.8, 0.3), 'pedestrian': (0.95, 0.3, 0.2), 'bicycle': (0.2, 0.5, 1.0),
          'motorcycle': (0.2, 0.5, 1.0), 'truck': (0.9, 0.7, 0.1), 'bus': (0.9, 0.7, 0.1)}


def tf_broadcaster(node):
    """TransformBroadcaster that sends only the newest pose. By default ROS keeps 100 and delivers them
    in order, so one lost message holds back all later ones: RViz was up to 3 s late."""
    return TransformBroadcaster(node, qos=QoSProfile(depth=1))


def quaternion(yaw):
    return Quaternion(z=float(np.sin(yaw / 2)), w=float(np.cos(yaw / 2)))


def points_from_msg(msg):
    pts = point_cloud2.read_points_numpy(msg, ('x', 'y', 'z'), skip_nans=True)
    return np.asarray(pts, float).reshape(-1, 3)


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def timed_points_from_msg(msg):
    """Return xyz and per-point time in seconds after the header stamp (None if absent)."""
    names = {f.name for f in msg.fields}
    key = next((k for k in ('time', 't', 'timestamp') if k in names), None)
    arr = point_cloud2.read_points(msg, ['x', 'y', 'z'] + ([key] if key else []))
    pts = np.stack([arr[k].astype(float).ravel() for k in 'xyz'], 1)
    ok = np.isfinite(pts).all(1)
    if key is None:
        return pts[ok], None
    t = arr[key].astype(float).ravel()[ok]
    if arr[key].dtype.kind in 'iu':                 # integer clocks count nanoseconds
        t = t * 1e-9
    if len(t) and abs(t[0]) > 1e6:                  # absolute time
        t = t - stamp_seconds(msg.header.stamp)
    return pts[ok], t


def timed_cloud_msg(pts, times, header):
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(('x', 'y', 'z', 'time'))]
    return point_cloud2.create_cloud(header, fields, np.c_[pts, times].astype(np.float32))


def fill_pose(pose, T):
    pose.position.x, pose.position.y, pose.position.z = map(float, T[:3, 3])
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    pose.orientation = Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))
    return pose


def fill_transform(transform, T):
    pose = fill_pose(Pose(), T)
    p = pose.position
    transform.translation.x, transform.translation.y, transform.translation.z = p.x, p.y, p.z
    transform.rotation = pose.orientation


def transform_matrix(transform):
    q, t = transform.rotation, transform.translation
    return se3.make(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [t.x, t.y, t.z])


def pose_matrix(pose):
    q, t = pose.orientation, pose.position
    return se3.make(Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(), [t.x, t.y, t.z])


def path_msg(path, header):
    msg = PathMsg(header=header)
    for (x, y), yaw in zip(path.xy, path.yaw):
        p = PoseStamped(header=header)
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation = quaternion(yaw)
        msg.poses.append(p)
    return msg


def detections_msg(boxes, header, z=None):
    msg = Detection3DArray(header=header)
    for b in boxes:
        d = Detection3D(header=header, id=str(b.id))
        d.bbox.center.position = Point(x=float(b.x), y=float(b.y), z=float(b.z if z is None else z))
        d.bbox.center.orientation = quaternion(b.yaw)
        d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = map(float, (b.length, b.width, b.height))
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id, hyp.hypothesis.score = b.label, float(b.score)
        hyp.pose.pose = d.bbox.center
        d.results.append(hyp)
        msg.detections.append(d)
    return msg


def marker_msg(boxes, header, z=None, color=None, alpha=0.6, ns='objects', notes=True):
    """Boxes; with `notes` also their class, id and speed, and an arrow as long as the way they
    travel in one second. RViz can hide each of these namespaces."""
    msg = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
    for i, b in enumerate(boxes):
        m = Marker(header=header, ns=ns, id=i, type=Marker.CUBE, action=Marker.ADD)
        m.pose.position = Point(x=float(b.x), y=float(b.y), z=float(b.z if z is None else z))
        m.pose.orientation = quaternion(b.yaw)
        m.scale.x, m.scale.y, m.scale.z = map(float, (b.length, b.width, b.height))
        m.color.r, m.color.g, m.color.b, m.color.a = (
            *(color or COLORS.get(b.label, (0.7, 0.7, 0.7))), alpha)
        msg.markers.append(m)
        if not notes:
            continue
        speed = float(np.hypot(b.vx, b.vy))
        text = Marker(header=header, ns='text', id=i, type=Marker.TEXT_VIEW_FACING)
        text.pose.position = Point(x=m.pose.position.x, y=m.pose.position.y,
                                   z=m.pose.position.z + b.height / 2 + 0.6)
        text.scale.z, text.color = 0.8, ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        text.text = ' '.join([b.label] * (b.label != 'unknown') + [f'#{b.id}'] * (b.id >= 0)
                             + [f'{speed:.1f} m/s'] * (speed > 0.5))
        if text.text:
            msg.markers.append(text)
        if speed > 0.5:
            arrow = Marker(header=header, ns='velocity', id=i, type=Marker.ARROW)
            arrow.color = ColorRGBA(r=m.color.r, g=m.color.g, b=m.color.b, a=1.0)
            arrow.pose.orientation.w = 1.0
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.15, 0.4, 0.5
            p = m.pose.position
            arrow.points = [p, Point(x=p.x + float(b.vx), y=p.y + float(b.vy), z=p.z)]
            msg.markers.append(arrow)
    return msg


def plan_msg(points, header):
    """[N, 2] positions -> nav_msgs/Path that starts at the origin of the frame."""
    msg = PathMsg(header=header)
    p = np.r_[np.zeros((1, 2)), points]
    ahead = np.diff(p, axis=0, append=p[-1:])
    ahead[-1] = ahead[-2]
    for (x, y), yaw in zip(p, np.arctan2(ahead[:, 1], ahead[:, 0])):
        pose = PoseStamped(header=header)
        pose.pose.position.x, pose.pose.position.y = float(x), float(y)
        pose.pose.orientation.z, pose.pose.orientation.w = np.sin(yaw / 2), np.cos(yaw / 2)
        msg.poses.append(pose)
    return msg


def line_markers(result, keep, min_score, header, ground=-1.8):
    """Road lines and predicted paths of the kept objects, in the LiDAR frame."""
    out = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])

    def add(kind, points, z, color, width):
        m = Marker(header=header, ns=kind, id=len(out.markers), type=Marker.LINE_STRIP)
        m.pose.orientation.w, m.scale.x = 1.0, width
        m.color.r, m.color.g, m.color.b, m.color.a = (*color, 1.0)
        m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y in points]
        out.markers.append(m)
    colors = ((0.3, 0.6, 1.0), (1.0, 0.8, 0.2), (0.9, 0.3, 0.3))   # crossing, divider, boundary
    if 'map_lines' in result:
        for line, k, s in zip(result['map_lines'], result['map_labels'], result['map_scores']):
            if s >= min_score:
                add('road', line, ground, colors[int(k)], 0.15)
    if 'futures' in result:
        for path, box in zip(result['futures'][keep], result['boxes'][keep]):
            if np.linalg.norm(path[-1] - path[0]) > 1.0:   # standing objects need no line
                add('future', path, box[2], (0.3, 1.0, 0.5), 0.1)
    return out


def strip(header, ns, number, points, color, width, z=0.0, alpha=1.0, dashed=False):
    """A line through [N, 2] points; dashed: every other piece is left out."""
    m = Marker(header=header, ns=ns, id=number,
               type=Marker.LINE_LIST if dashed else Marker.LINE_STRIP)
    m.pose.orientation.w, m.scale.x = 1.0, float(width)
    m.color = ColorRGBA(r=float(color[0]), g=float(color[1]), b=float(color[2]), a=float(alpha))
    m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y in points]
    if dashed:
        m.points = [p for i in range(0, len(m.points) - 1, 2) for p in m.points[i:i + 2]]
    return m



def road_markers(ref, header, lane=3.5):
    """Two lanes: the one that the route follows, and the one to its left."""
    s = np.arange(0, ref.length, 2.0)
    return MarkerArray(markers=[
        strip(header, 'road', i, ref.to_xy(s, np.full(len(s), d)), (0.75, 0.75, 0.75), 0.12,
              dashed=d == lane / 2) for i, d in enumerate((-lane / 2, lane / 2, 1.5 * lane))])


def planner_markers(candidates, chosen, objects, header, horizon=5.0):
    """What the planner considered: every candidate path with its cost (red: it hits something),
    and where it expects the objects to go."""
    out = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
    for i, (offset, cost, hit, points) in enumerate(candidates):
        if len(points) < 2:
            continue
        best = offset == chosen
        color = (0.1, 0.9, 1.0) if best else (1.0, 0.25, 0.2) if hit else (0.5, 0.8, 0.4)
        out.markers.append(strip(header, 'candidates', i, points[::4], color,
                                 0.25 if best else 0.08, 0.1, 1.0 if best else 0.7))
        text = Marker(header=header, ns='cost', id=i, type=Marker.TEXT_VIEW_FACING,
                      text=f'{cost:.1f}')
        x, y = points[min(64 + 8 * (i % 3), len(points) - 1)]          # three rows, to be readable
        text.pose.position = Point(x=float(x), y=float(y), z=0.5)
        text.scale.z, text.color = 0.8, ColorRGBA(r=color[0], g=color[1], b=color[2], a=1.0)
        out.markers.append(text)
    for i, o in enumerate(objects):
        if np.hypot(o.vx, o.vy) > 0.5:
            x, y = o.motion(np.linspace(0, horizon, 11))[:2]
            out.markers.append(strip(header, 'prediction', i, np.c_[x, y],
                                     (1.0, 0.8, 0.1), 0.2, 0.3, dashed=True))
    return out


def image_msg(image, header):
    h, w = image.shape[:2]
    return Image(header=header, height=h, width=w, encoding='rgb8', step=3 * w,
                 data=image.tobytes())


LIGHT_COLORS = {'red': (1.0, 0.1, 0.1), 'yellow': (1.0, 0.8, 0.0), 'green': (0.1, 1.0, 0.2),
                'unknown': (0.5, 0.5, 0.5)}


def map_markers(road_map, header):
    """Edges of the lanes, stop lines and crosswalks."""
    out, white, yellow = [], (0.75, 0.75, 0.75), (0.85, 0.65, 0.1)
    for i, lane in enumerate(road_map.lanes.values()):
        if lane.junction:
            s = np.arange(0, lane.path.length, 1.5)
            out.append(strip(header, 'junction', i, lane.path.to_xy(s, np.zeros(len(s))), (0.4, 0.45, 0.5),
                             0.08, dashed=True))
            continue
        left, right = side_lines(lane)
        beside = road_map.beside[lane.name]
        out.append(strip(header, 'road', 2 * i, left[::4] if 'left' in beside else left,
                         white if 'left' in beside else yellow, 0.12, dashed='left' in beside))
        if 'right' not in beside:
            out.append(strip(header, 'road', 2 * i + 1, right, white, 0.12))
        if lane.light or lane.stop_sign or lane.minor:
            out.append(strip(header, 'stop_line', i, stop_line(lane),
                             (0.9, 0.3, 0.3) if lane.stop_sign else (0.95, 0.95, 0.95), 0.4,
                             dashed=False))
    for i, walk in enumerate(road_map.crosswalks):
        axis = (walk.end - walk.start) / np.linalg.norm(walk.end - walk.start)
        side = np.array([-axis[1], axis[0]]) * walk.width / 2
        for k, u in enumerate(np.arange(0.5, np.linalg.norm(walk.end - walk.start), 1.2)):
            at = walk.start + axis * u
            out.append(strip(header, 'crosswalk', 100 * i + k, [at - side, at + side],
                             (0.9, 0.9, 0.9), 0.5))
    return MarkerArray(markers=out)


def decision_markers(decision, ego, road_map, signals, header):
    """What the decision is based on: lights, walls at the stops, and the reason above the car."""
    out = []

    def add(ns, number, kind, xyz, size, color, text='', yaw=0.0):
        m = Marker(header=header, ns=ns, id=number, type=kind, text=text)
        m.pose.position = Point(**{k: float(v) for k, v in zip('xyz', xyz)})
        m.pose.orientation = quaternion(yaw)
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
        m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=0.55 if ns == 'stops' else 1.0)
        out.append(m)
    for i, lane in enumerate(road_map.lanes.values() if road_map else ()):
        if lane.light:
            x, y = lane.path.xy[-1]
            add('lights', i, Marker.SPHERE, (x, y, 4.0), (1.2, 1.2, 1.2),
                LIGHT_COLORS[signals.get(lane.light, 'unknown')])
    for i, ((_, reason), wall) in enumerate(zip(decision.stops, decision.walls())):
        if np.hypot(wall.x - ego.x, wall.y - ego.y) < 60:
            add('stops', i, Marker.CUBE, (wall.x, wall.y, 1.0), (0.3, 3.3, 2.0), (1.0, 0.2, 0.2),
                yaw=wall.yaw)
            add('stop_reasons', i, Marker.TEXT_VIEW_FACING, (wall.x, wall.y, 2.6 + 1.1 * i), (0, 0, 1.0),
                (1.0, 0.6, 0.6), reason)
    say = decision.reason + (f' [{decision.indicator}]' if decision.indicator else '')
    if say:
        add('reason', 0, Marker.TEXT_VIEW_FACING, (ego.x, ego.y, 4.0), (0, 0, 1.0), (1.0, 1.0, 0.6), say)
    return out
