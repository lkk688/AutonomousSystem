"""The roads of a CARLA map as a RoadMap, so that routing and traffic rules work there unchanged."""
import numpy as np

from .geometry import Path, wrap
from .road_map import Crosswalk, Lane, RoadMap, Route


def name_of(w):
    return f'{w.road_id}_{w.section_id}_{w.lane_id}'


def xy(location):
    return np.array([location.x, -location.y])


class CarlaMap(RoadMap):
    """world: carla.World. Takes the lanes within `reach` metres of a place, because large maps have thousands."""

    def __init__(self, world, around, reach=250.0, speed_limit=8.3):
        import carla
        self.source, centre = world.get_map(), xy(around)
        self.lanes, self.junctions, self.lights, ends = {}, {}, {}, {}
        for first, last in self.source.get_topology():
            name = name_of(first)
            if name in self.lanes or first.lane_type != carla.LaneType.Driving or min(
                    np.hypot(*(xy(w.transform.location) - centre)) for w in (first, last)) > reach:
                continue
            way = [first] + first.next_until_lane_end(0.5)
            p = np.array([xy(w.transform.location) for w in way])
            p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.05]]
            if len(p) < 4:                                        # a sliver between two sections
                q = xy(last.transform.location)
                if np.hypot(*(q - p[0])) < 0.3:
                    q = p[0] + 0.3 * self._ahead(first)
                p = p[0] + np.linspace(0, 1, 4)[:, None] * (q - p[0])
            path, ends[name] = Path(p), way[-1]
            turn = float(wrap(self._yaw(way[-1]) - self._yaw(first)))
            self.lanes[name] = Lane(name, path, speed_limit, str(first.junction_id) if first.is_junction else '', turn,
                                    width=first.lane_width)
        self._ends = ends
        self._connect()
        self._signs(world)
        self.junctions = {v.junction: {} for v in self.lanes.values() if v.junction}
        self._find_conflicts()
        self._xy = np.concatenate([v.path.xy for v in self.lanes.values()])
        self._of = np.concatenate([np.full(len(v.path.xy), i) for i, v in enumerate(self.lanes.values())])
        self._names = list(self.lanes)
        self.crosswalks = self._walks(centre, reach)

    @staticmethod
    def _yaw(w):
        return -np.radians(w.transform.rotation.yaw)

    def _ahead(self, w):
        return np.array([np.cos(self._yaw(w)), np.sin(self._yaw(w))])

    def _connect(self):
        self.next = {n: [] for n in self.lanes}
        self.before = {n: [] for n in self.lanes}
        self.beside = {n: {} for n in self.lanes}
        for name, w in self._ends.items():
            found = []
            for step in (0.3, 0.8, 1.5):                          # the end may be a little before the end
                found = [m for m in dict.fromkeys(name_of(x) for x in w.next(step)) if m != name and m in self.lanes]
                if found:
                    break
            for m in found:
                self.next[name].append(m)
                self.before[m].append(name)
            lane = self.lanes[name]
            if lane.junction:
                continue
            for side, x in (('left', w.get_left_waypoint()), ('right', w.get_right_waypoint())):
                if x and x.lane_id * w.lane_id > 0 and name_of(x) in self.lanes and lane.path.length > 5:
                    self.beside[name][side] = name_of(x)

    def _find_conflicts(self):
        """As RoadMap, but with lanes of one junction grouped first: there are many more."""
        everything, self.conflicts = self.lanes, {n: [] for n in self.lanes}
        groups = {}
        for v in everything.values():
            if v.junction:
                groups.setdefault(v.junction, {})[v.name] = v
        for group in groups.values():
            self.lanes, kept = group, self.conflicts
            super()._find_conflicts()
            found, self.conflicts = self.conflicts, kept
            self.conflicts.update(found)
        self.lanes = everything

    def approach(self, name):
        return self.lanes[self.before[name][0]] if self.before[name] else self.lanes[name]

    def _signs(self, world):
        self.actors = {}
        for a in world.get_actors().filter('traffic.traffic_light*'):
            names = set()
            for w in list(a.get_affected_lane_waypoints()) + list(a.get_stop_waypoints()):
                n = name_of(w)
                if n in self.lanes:
                    names |= set(self.before[n]) if self.lanes[n].junction else {n}
            names = {n for n in names if any(self.lanes[m].junction for m in self.next[n])}
            if names:
                key = f'light{a.id}'
                self.actors[key], self.lights[key] = a, {'lanes': sorted(names), 'heads': []}
                for n in names:
                    self.lanes[n].light = key
        for name, w in self._ends.items():
            if self.lanes[name].junction or not any(self.lanes[m].junction for m in self.next[name]):
                continue
            back = w.previous(8.0)
            for kind, attribute in (('206', 'stop_sign'), ('205', 'minor')):
                if back and back[0].get_landmarks_of_type(12.0, kind, False):
                    setattr(self.lanes[name], attribute, True)

    def _walks(self, centre, reach):
        out, ring = [], []
        for c in self.source.get_crosswalks():
            p = xy(c)
            ring.append(p)
            if len(ring) > 3 and np.hypot(*(ring[0] - p)) < 0.01:          # closed
                q = np.array(ring[:4])
                ring = []
                if np.hypot(*(q.mean(0) - centre)) > reach or len(q) < 4:
                    continue
                sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
                if sides[0] + sides[2] > sides[1] + sides[3]:              # 0-1 and 2-3 are the long sides
                    a, b, width = (q[0] + q[3]) / 2, (q[1] + q[2]) / 2, (sides[1] + sides[3]) / 2
                else:
                    a, b, width = (q[0] + q[1]) / 2, (q[2] + q[3]) / 2, (sides[0] + sides[2]) / 2
                out.append(Crosswalk(f'walk{len(out)}', a, b, float(width)))
        return out

    def signals(self):
        """{light: colour}, from the simulator."""
        return {k: str(a.get_state()).split('.')[-1].lower() for k, a in self.actors.items()}

    def wander(self, start, s, length, rng):
        """A route that follows the road for `length` metres and turns at random; no U-turns."""
        lanes, left = [start], length - (self.lanes[start].path.length - s)
        while left > 0:
            ways = [n for n in self.next[lanes[-1]] if abs(self.lanes[n].turn) < 2.2 and n not in lanes]
            if not ways:
                break
            lanes.append(ways[int(rng.integers(len(ways)))])
            left -= self.lanes[lanes[-1]].path.length
        while len(lanes) > 1 and self.lanes[lanes[-1]].junction:           # do not stop inside a junction
            lanes.pop()
        goal = self.lanes[lanes[-1]].path.length + (left if left < 0 and not self.lanes[lanes[-1]].junction else 0)
        return Route(self, lanes, float(max(goal, 5.0)))
