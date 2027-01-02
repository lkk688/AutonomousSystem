"""Lane map and routing.

A map is a YAML file that lists lanes by their first and last pose; a smooth curve joins the two.
What follows from the geometry is worked out here: which lane continues which, which lanes lie side by
side, and where the lanes of a junction cross. Lanes end at the stop line, so lights and stop signs belong
to the end of a lane.
"""
import heapq
from dataclasses import dataclass

import numpy as np

from .geometry import Path, rot, wrap

STEP = 0.5
ROOM = 45.0          # m, a lane change and some waiting for a gap
TOUCH = 3.0              # centre lines closer than this are in conflict, m


@dataclass
class Lane:
    name: str
    path: Path
    speed_limit: float
    junction: str = ''
    turn: float = 0.0        # change of heading, rad; left is positive
    light: str = ''          # of the stop line at the end
    stop_sign: bool = False  # at the end
    minor: bool = False      # has to give way at the junction ahead
    width: float = 3.5


@dataclass
class Head:
    """One housing of a traffic light. Those with the same name always show the same."""
    name: str
    position: np.ndarray     # of its middle, [x, y, z] in the map
    yaw: float               # direction in which it shines
    size: tuple = (0.4, 1.1)  # width, height in m


@dataclass
class Crosswalk:
    name: str
    start: np.ndarray
    end: np.ndarray
    width: float = 4.0

    def locate(self, x, y):
        """Distance along the crosswalk from its start, and distance from its middle line."""
        axis = (self.end - self.start) / np.linalg.norm(self.end - self.start)
        d = np.array([x, y]) - self.start
        return float(d @ axis), float(abs(d[0] * axis[1] - d[1] * axis[0]))


def curve(x0, y0, deg0, x1, y1, deg1):
    """Centre line between two poses: a cubic Bezier curve, close to an arc for a 90 degree turn."""
    p, q = np.array([x0, y0], float), np.array([x1, y1], float)
    a, b = (np.array([np.cos(r), np.sin(r)]) for r in np.radians([deg0, deg1]))
    turning = min(1.0, abs(wrap(np.radians(deg1 - deg0))) / (np.pi / 2))
    k = 1 / 3 + (0.5523 - 1 / 3) * turning
    c0, c1 = p + a * k * abs((q - p) @ a), q - b * k * abs((q - p) @ b)
    t = np.linspace(0, 1, 400)[:, None]
    fine = (1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1 + t ** 3 * q
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    at = np.linspace(0, s[-1], max(3, int(s[-1] / STEP) + 1))
    return np.c_[np.interp(at, s, fine[:, 0]), np.interp(at, s, fine[:, 1])]


class RoadMap:
    def __init__(self, cfg):
        speed = float(cfg.get('speed_limit', 10.0))
        self.lanes, self.junctions, self.lights = {}, cfg.get('junctions') or {}, {}
        self.crosswalks = [Crosswalk(k, np.array(c['from'], float), np.array(c['to'], float),
                                     c.get('width', 4.0))
                           for k, c in (cfg.get('crosswalks') or {}).items()]
        limits = cfg.get('speed_limits') or {}
        for where, poses in [('', cfg['lanes'])] + [(j, c['lanes']) for j, c in self.junctions.items()]:
            for name, pose in poses.items():
                if name in self.lanes:
                    raise ValueError(f'Lane "{name}" is listed twice')
                self.lanes[name] = Lane(name, Path(curve(*pose)), limits.get(name, speed), where,
                                        float(wrap(np.radians(pose[5] - pose[2]))))
        for c in self.junctions.values():
            for light, phase in (c.get('lights') or {}).items():
                self.lights[light] = phase
                for name in phase['lanes']:
                    self.lanes[name].light = light
            for key, attribute in (('stop', 'stop_sign'), ('minor', 'minor')):
                for name in c.get(key) or ():
                    setattr(self.lanes[name], attribute, True)
        self._connect()
        self._find_conflicts()
        self._xy = np.concatenate([v.path.xy for v in self.lanes.values()])
        self._of = np.concatenate([np.full(len(v.path.xy), i) for i, v in enumerate(self.lanes.values())])
        self._names = list(self.lanes)

    def _connect(self):
        self.next = {n: [] for n in self.lanes}
        self.before = {n: [] for n in self.lanes}
        self.beside = {n: {} for n in self.lanes}           # 'left' or 'right' -> lane
        for a in self.lanes.values():
            for b in self.lanes.values():
                if a is b:
                    continue
                turned = abs(wrap(a.path.yaw[-1] - b.path.yaw[0]))
                if np.hypot(*(a.path.xy[-1] - b.path.xy[0])) < 0.5 and turned < 0.2:
                    self.next[a.name].append(b.name)
                    self.before[b.name].append(a.name)
                if a.junction or b.junction or abs(wrap(a.path.yaw[0] - b.path.yaw[0])) > 0.2:
                    continue
                ends = [a.path.project(*b.path.xy[i]) for i in (0, -1)]
                side = ends[0][1]
                if (abs(ends[0][0]) < 2 and abs(ends[1][0] - a.path.length) < 2
                        and abs(ends[1][1] - side) < 0.5 and 2.5 < abs(side) < 4.5):
                    self.beside[a.name]['left' if side > 0 else 'right'] = b.name

    def _find_conflicts(self):
        """conflicts[a] = [(b, (from, to) on a, (from, to) on b)] for lanes of one junction."""
        self.conflicts = {n: [] for n in self.lanes}
        for a in self.lanes.values():
            for b in self.lanes.values():
                if a is b or not a.junction or a.junction != b.junction:
                    continue
                if set(self.before[a.name]) & set(self.before[b.name]):
                    continue                                  # they part, they do not cross
                near = np.linalg.norm(a.path.xy[:, None] - b.path.xy[None], axis=-1) < TOUCH
                if near.any():
                    on_a, on_b = (np.flatnonzero(near.any(i)) for i in (1, 0))
                    self.conflicts[a.name].append((b.name, tuple(a.path.s[on_a[[0, -1]]]),
                                                   tuple(b.path.s[on_b[[0, -1]]])))

    def approach(self, name):
        """The lane that leads into a junction lane."""
        return self.lanes[self.before[name][0]]

    def gives_way(self, a, b):
        """Does junction lane a have to let traffic on b pass? Side roads give way to the main road,
        and among equals who turns left gives way. At an all-way stop it is a matter of order."""
        pa, pb = self.approach(a), self.approach(b)
        if pa.stop_sign and pb.stop_sign:
            return False

        def rank(lane, before):
            return 2 * before.minor + (self.lanes[lane].turn > 0.5)
        return rank(a, pa) > rank(b, pb)

    def lanes_at(self, x, y, yaw=None, reach=2.0):
        """[(lane, s, d)] at a point, nearest first; with yaw, only lanes in that direction."""
        dist = np.hypot(*(self._xy - [x, y]).T)
        out = []
        for i in np.unique(self._of[dist < reach + STEP]):
            lane = self.lanes[self._names[i]]
            s, d = lane.path.project(x, y)
            if abs(d) > reach or not -1 <= s <= lane.path.length + 1:
                continue
            if yaw is None or abs(wrap(yaw - lane.path.at(s)[2])) < 0.8:
                out.append((lane.name, s, d))
        return sorted(out, key=lambda v: abs(v[2]))

    def lanes_of(self, box):
        """Like lanes_at for an object. A slow one may point anywhere: its box tells little."""
        fast = np.hypot(box.vx, box.vy) > 1.0
        return self.lanes_at(box.x, box.y, np.arctan2(box.vy, box.vx) if fast else None)

    def upstream(self, name, reach=90.0):
        """{lane: distance from its start to the start of `name`} for lanes that lead there."""
        out, todo = {name: 0.0}, [name]
        while todo:
            lane = todo.pop()
            for b in self.before[lane]:
                if b not in out and out[lane] < reach:
                    out[b] = out[lane] + self.lanes[b].path.length
                    todo.append(b)
        return out

    def light_state(self, light, t):
        """What a light shows t seconds after the start: green during [from, to), then yellow, else red."""
        p = self.lights[light]
        t = t % p['cycle']
        start, end = p['green']
        return 'green' if start <= t < end else 'yellow' if end <= t < end + p.get('yellow', 3) else 'red'

    def heads(self):
        """Where the lights hang: listed in the map as `heads: [[x, y, z, heading], ...]`, or one above every
        lane, on the far side of the junction."""
        out = []
        for light, phase in self.lights.items():
            places = phase.get('heads')
            if places is None:
                places = []
                for name in phase['lanes']:
                    path, across = self.lanes[name].path, [20.0]
                    way = path.xy[-1] - path.xy[-2]
                    way = way / np.linalg.norm(way)
                    across += [float((self.lanes[n].path.xy[-1] - path.xy[-1]) @ way)
                               for n in self.next[name] if abs(self.lanes[n].turn) < 0.5]
                    x, y = path.xy[-1] + way * (across[-1] + 1.0)
                    places.append([x, y, 5.5, np.degrees(np.arctan2(-way[1], -way[0]))])
            out += [Head(light, np.array(p[:3], float), float(np.radians(p[3]))) for p in places]
        return out

    def find_route(self, start, goal, change_cost=30.0):
        """Names of the lanes on the cheapest way (Dijkstra). Two neighbours in a row: change lanes."""
        for name in (start, goal):
            if name not in self.lanes:
                raise ValueError(f'No lane "{name}" in the map')
        queue, done = [(0.0, [start])], set()
        while queue:
            cost, way = heapq.heappop(queue)
            here = way[-1]
            if here == goal:
                return way
            if here in done:
                continue
            done.add(here)
            steps = [(self.lanes[here].path.length, n) for n in self.next[here]]
            steps += [(change_cost + (200.0 if self.beside_for(way, n) < ROOM else 0.0), n)
                      for n in self.beside[here].values()]
            for extra, n in steps:
                if n not in done:
                    heapq.heappush(queue, (cost + extra, way + [n]))
        raise ValueError(f'No way from lane "{start}" to lane "{goal}"')

    def beside_for(self, way, target):
        """Metres over which `way` has the target lane beside it. A lane change needs room, and to wait for a gap."""
        metres, targets = 0.0, {target}
        for name in way[::-1]:
            if not targets & set(self.beside[name].values()):
                break
            metres += self.lanes[name].path.length
            targets = {n for t in targets for n in self.before[t]}
        return metres


class Route:
    """The lanes to follow, and the path along them.

    The path only covers the lanes up to the next lane change. `change` extends it into the next lane;
    what lies behind stays as it was, so distances along the path keep their meaning.
    """

    def __init__(self, road_map, lanes, goal_s=None):
        self.map, self.lanes = road_map, list(lanes)
        self.goal_s = road_map.lanes[lanes[-1]].path.length if goal_s is None else goal_s
        self.legs = [[lanes[0]]]
        for a, b in zip(lanes, lanes[1:]):
            if b in road_map.next[a]:
                self.legs[-1].append(b)
            elif b in road_map.beside[a].values():
                self.legs.append([b])
            else:
                raise ValueError(f'Lane "{b}" does not follow "{a}"')
        for old, new in zip(self.legs, self.legs[1:]):        # the change may begin in an earlier lane
            for lane in old[-2::-1]:
                both = set(road_map.beside[lane].values()) & set(road_map.before[new[0]])
                if not both:
                    break
                new.insert(0, both.pop())
        self.changed, self.side = None, ''                   # (from, to) of the latest lane change
        self._set(self._points(self.legs[0]), self.legs[0])

    def _points(self, leg):
        last = leg is self.legs[-1]
        parts = []
        for name in leg:
            p = self.map.lanes[name].path
            keep = p.s <= self.goal_s if last and name == leg[-1] else np.ones(len(p.s), bool)
            parts.append(p.xy[keep] if name == leg[0] else p.xy[keep][1:])
        return np.concatenate(parts)

    def _set(self, xy, names, past=()):
        self.path = Path(xy)
        self.spans = list(past)                               # (lane, from, to) along the path
        for name in names:
            p = self.map.lanes[name].path
            a, b = self.path.project(*p.xy[0])[0], self.path.project(*p.xy[-1])[0]
            if self.spans:
                a = self.spans[-1][2]
            self.spans.append((name, a, b))
        self.crosswalks = []                                  # (s, where on the crosswalk, crosswalk)
        for c in self.map.crosswalks:
            u, off = np.array([c.locate(*p) for p in self.path.xy]).T
            i = int(np.argmin(np.where((u >= 0) & (u <= np.linalg.norm(c.end - c.start)), off, np.inf)))
            if off[i] < STEP and 0 <= u[i] <= np.linalg.norm(c.end - c.start):
                self.crosswalks.append((float(self.path.s[i]), float(u[i]), c))

    @property
    def final(self):
        """True when no lane change is left, so the path ends at the goal."""
        return len(self.legs) == 1

    def span(self, s):
        """The (lane, from, to) at s."""
        return next((v for v in self.spans if s < v[2]), self.spans[-1])

    def target(self, s):
        """The lane to change to next, if it lies beside the path at s."""
        if self.final:
            return None
        beside = self.map.beside[self.span(s)[0]].values()
        return next((n for n in self.legs[1] if n in beside), None)

    def window(self):
        """(from, to) along the path where the next leg lies beside this one. Maps cut lanes into pieces, so this may
        span several lanes."""
        end = begin = self.spans[-1][2]
        for name, a, _ in self.spans[::-1]:
            if not set(self.map.beside[name].values()) & set(self.legs[1]):
                break
            begin = a
        return begin, end

    def change(self, s, length):
        """Move over to the next leg between s and s + length."""
        target = self.target(s)
        old = self.path
        leg = self.legs[1]
        names = leg[leg.index(target):]
        self.legs = [names] + self.legs[2:]
        new = Path(self._points(names))
        here = old.to_xy(s, 0.0)
        s0, d0 = new.project(*here)
        u = np.linspace(0, 1, max(4, int(length / STEP)))
        blend = d0 * (1 - (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5))
        across = new.to_xy(s0 + u * length, blend)
        xy = np.concatenate([old.xy[old.s < s - 0.1], across, new.xy[new.s > s0 + length + 0.1]])
        past = [(n, a, min(b, s)) for n, a, b in self.spans if a < s]
        self.changed, self.side = (s, s + length), 'right' if d0 > 0 else 'left'
        self._set(xy, names, past)

    def detour(self, lane, lanes):
        """Leave the current lane for a neighbour, and go to the goal from there along `lanes`."""
        legs = Route(self.map, lanes, self.goal_s).legs
        here = next(n for n in self.legs[0] if lane in self.map.beside[n].values())
        self.legs = [self.legs[0][:self.legs[0].index(here) + 1]] + legs

    def planned(self):
        """The route to the goal with all lane changes, made as early as possible. For display, and to
        measure progress."""
        r = Route(self.map, self.lanes, self.goal_s)
        s = 5.0
        while not r.final:
            while r.target(s) is None:
                s += 1.0
                if s > r.path.length:
                    raise ValueError('The route has a lane change where no lane is beside')
            r.change(s, 30.0)
            s += 30.0
        return r


def match_start(road_map, x, y, yaw):
    """Lane and s at a pose, for a route that begins or ends there. None if it is off the road."""
    found = road_map.lanes_at(x, y, yaw, reach=3.0)
    return found[0][:2] if found else None


def side_lines(lane):
    """Left and right edge of a lane, to draw it."""
    s = lane.path.s
    return [lane.path.to_xy(s, np.full(len(s), d)) for d in (lane.width / 2, -lane.width / 2)]


def stop_line(lane):
    x, y, yaw, _ = lane.path.at(lane.path.length)
    half = rot(yaw) @ [0, lane.width / 2]
    return np.array([[x, y] + half, [x, y] - half])
