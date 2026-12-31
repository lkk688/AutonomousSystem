"""Conversions between the ROS-free core types and ROS messages."""
import numpy as np
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
from nav_msgs.msg import Path as PathMsg
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointField
from sensor_msgs_py import point_cloud2
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

from .. import se3

COLORS = {'Car': (0.1, 0.8, 0.3), 'Pedestrian': (0.95, 0.3, 0.2), 'Cyclist': (0.2, 0.5, 1.0),
          'car': (0.1, 0.8, 0.3), 'pedestrian': (0.95, 0.3, 0.2), 'bicycle': (0.2, 0.5, 1.0),
          'motorcycle': (0.2, 0.5, 1.0), 'truck': (0.9, 0.7, 0.1), 'bus': (0.9, 0.7, 0.1)}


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


def marker_msg(boxes, header, z=None, color=None):
    msg = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
    for i, b in enumerate(boxes):
        m = Marker(header=header, ns='objects', id=i, type=Marker.CUBE, action=Marker.ADD)
        m.pose.position = Point(x=float(b.x), y=float(b.y), z=float(b.z if z is None else z))
        m.pose.orientation = quaternion(b.yaw)
        m.scale.x, m.scale.y, m.scale.z = map(float, (b.length, b.width, b.height))
        m.color.r, m.color.g, m.color.b, m.color.a = (
            *(color or COLORS.get(b.label, (0.7, 0.7, 0.7))), 0.6)
        msg.markers.append(m)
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
