"""Planning, split into path (where) and speed (when).

path_planner:  plan(ego, ref, objects) -> Path starting near the ego vehicle
speed_planner: plan(ego, path, objects, target_speed) -> (acceleration, speed setpoint)
Objects are Box in the world frame; Box.motion tells where they are predicted to be.

To show how a decision was made, a path planner may keep `candidates` and a speed planner `graph`;
closed_loop_node draws them if they exist.
"""
import numpy as np

from ..geometry import FRONT, Path, REAR, WIDTH, wrap
from ..registry import register


@register('path_planner', 'lane_follow')
class LaneFollow:
    """Follows the reference line and never leaves the lane."""

    def plan(self, ego, ref, objects):
        return ref


@register('path_planner', 'lattice')
class Lattice:
    """Samples lateral offsets in the Frenet frame, joins them with quintic polynomials
    and picks the cheapest collision-free one (after Werling et al., ICRA 2010).
    """

    def __init__(self, offsets=(-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0),
                 horizon=60.0, margin=0.6, comfort=0.6, w_comfort=8.0, w_offset=1.0, w_change=0.6, w_smooth=200.0):
        self.offsets, self.horizon, self.margin = np.array(offsets, float), horizon, margin
        self.comfort, self.w_comfort = comfort, w_comfort
        self.w_offset, self.w_change, self.w_smooth = w_offset, w_change, w_smooth
        self.last = 0.0           # lateral offset chosen in the previous cycle
        self.end = 0.0            # station where that manoeuvre finishes
        self.prev = None          # (s, d) samples of the previous plan
        self.candidates = []      # of the last cycle: (offset, cost, collides, points [N, 2])

    def plan(self, ego, ref, objects):
        s0, d0 = ref.project(ego.x, ego.y)
        _, _, ref_yaw, kappa = ref.at(s0)
        slope = np.tan(np.clip(wrap(ego.yaw - ref_yaw), -0.6, 0.6)) * (1 - kappa * d0)
        bend, on_plan = 0.0, False
        # Continue the previous plan while the vehicle is close to it. Restarting from the
        # measured pose every cycle would postpone the manoeuvre again and again.
        if self.prev is not None:
            ps, pd = self.prev
            planned = np.interp(s0, ps, pd)
            if abs(planned - d0) < 0.5:
                h = 1.0
                left, right = np.interp([s0 - h, s0 + h], ps, pd)
                d0, slope = planned, (right - left) / (2 * h)
                on_plan = True
                bend = (left - 2 * planned + right) / h ** 2
        ds = np.arange(0, self.horizon, 0.5)
        full = float(np.clip(3.0 * ego.v, 10.0, 40.0))   # length of a new manoeuvre
        t = np.arange(0, self.horizon, 0.5) / max(ego.v, 3.0)

        moving = self._in_road_frame(ref, t, objects)
        best, options = None, []
        for d1 in self.offsets:
            L = max(self.end - s0, full / 2) if on_plan and d1 == self.last else full
            # Quintic with d, d', d'' fixed at both ends (d' = d'' = 0 at the far end).
            A = np.array([[L ** 3, L ** 4, L ** 5], [3 * L ** 2, 4 * L ** 3, 5 * L ** 4],
                          [6 * L, 12 * L ** 2, 20 * L ** 3]])
            a3, a4, a5 = np.linalg.solve(
                A, [d1 - d0 - slope * L - bend * L ** 2 / 2, -slope - bend * L, -bend])
            u = np.minimum(ds, L)
            d = d0 + slope * u + bend / 2 * u ** 2 + a3 * u ** 3 + a4 * u ** 4 + a5 * u ** 5
            curv = np.where(ds < L, bend + 6 * a3 * u + 12 * a4 * u ** 2 + 20 * a5 * u ** 3, 0)
            cost = (self.w_offset * d1 ** 2 + self.w_change * (d1 - self.last) ** 2
                    + self.w_smooth * float((curv ** 2).mean()))
            # The extra comfort margin keeps the choice stable when perception jitters.
            if self._first_conflict(s0 + ds, d, moving, self.margin + self.comfort) is not None:
                cost += self.w_comfort
            hit = self._first_conflict(s0 + ds, d, moving, self.margin)
            if hit is not None:
                cost += 1000.0 / (1.0 + ds[hit] / 10.0)   # prefer conflicts further away
            options.append((float(d1), float(cost), hit is not None, d))
            if best is None or cost < best[0]:
                best = (cost, d1, d, L)
        _, self.last, d, L = best
        self.end = s0 + L
        s = s0 + ds
        self.candidates = [(d1, cost, hit, ref.to_xy(s, lat)[s <= ref.length])
                           for d1, cost, hit, lat in options]
        # Keep a short tail behind the rear axle so projections stay well defined.
        back = np.arange(-4.0, 0, 0.5)
        tail = d0 + slope * back
        if on_plan:                # after a restart the old plan would leave a step here
            tail = np.interp(s0 + back, *self.prev, left=tail[0])
        s, d = np.r_[s0 + back, s], np.r_[tail, d]
        self.prev = (s, d)
        inside = (s >= 0) & (s <= ref.length)
        if inside.sum() < 5:
            return ref
        return Path(ref.to_xy(s[inside], d[inside]))

    @staticmethod
    def _in_road_frame(ref, t, objects):
        """Station and offset of every object over the times t, and its half length and width."""
        out = []
        for o in objects:
            so, do = ref.project(o.x, o.y)
            yaw = ref.at(so)[2]
            vs = o.vx * np.cos(yaw) + o.vy * np.sin(yaw)
            vd = -o.vx * np.sin(yaw) + o.vy * np.cos(yaw)
            half = half_extents(o, yaw)
            so, do = so + vs * t, do + vd * t
            if o.future is not None:
                when = np.linspace(0, t[-1], 13)
                x, y = o.motion(when)[:2]
                so, do = (np.interp(t, when, a)
                          for a in zip(*(ref.project(*p) for p in zip(x, y))))
            out.append((so, do, *half))
        return out

    @staticmethod
    def _first_conflict(s, d, moving, margin):
        first = None
        for so, do, half_l, half_w in moving:
            rel = so - s
            hit = ((rel > -REAR - half_l - 1.0) & (rel < FRONT + half_l + 1.0)
                   & (np.abs(do - d) < half_w + WIDTH / 2 + margin))
            if hit.any():
                i = int(hit.argmax())
                first = i if first is None else min(first, i)
        return first


def half_extents(o, yaw):
    """Half length and width of a box measured along and across heading `yaw`."""
    c, s = abs(np.cos(o.yaw - yaw)), abs(np.sin(o.yaw - yaw))
    return (o.length * c + o.width * s) / 2, (o.length * s + o.width * c) / 2


def comes_from_behind(ego, o):
    """Is the object still entirely behind our car and moving the same way? Then its driver has to keep the
    distance. Braking for it would be wrong, and dangerous if it follows closely."""
    c, s = np.cos(ego.yaw), np.sin(ego.yaw)
    ahead = (o.x - ego.x) * c + (o.y - ego.y) * s
    along, across = o.vx * c + o.vy * s, -o.vx * s + o.vy * c
    return ahead + half_extents(o, ego.yaw)[0] < -REAR and along > 0.5 and abs(across) < along


def blocked_intervals(ego, path, objects, times, margin, slack=0.0):
    """Yields (time index, lo, hi, speed along path, object): distances ahead of the ego rear axle
    that would touch an object within `slack` seconds of that time. Traffic from behind does not count.
    """
    s0, _ = path.project(ego.x, ego.y)
    for o in objects:
        if comes_from_behind(ego, o):
            continue
        for k, (x, y, vx, vy, heading) in enumerate(zip(*o.motion(times))):
            so, do = path.project(x, y)
            if so <= 0 or so >= path.length:
                continue
            yaw = path.at(so)[2]
            half_l, half_w = half_extents(o, yaw - heading + o.yaw)
            v_lon = vx * np.cos(yaw) + vy * np.sin(yaw)
            v_lat = -vx * np.sin(yaw) + vy * np.cos(yaw)
            half_l, half_w = half_l + abs(v_lon) * slack, half_w + abs(v_lat) * slack
            if abs(do) < half_w + WIDTH / 2 + margin and so + half_l > s0 - REAR:
                yield (k, so - half_l - FRONT - s0, so + half_l + REAR - s0, v_lon, o)


@register('speed_planner', 'cruise')
class Cruise:
    """Holds the target speed and ignores obstacles. A baseline that should crash."""

    def __init__(self, gain=0.8):
        self.gain = gain

    def plan(self, ego, path, objects, target_speed):
        return float(np.clip(self.gain * (target_speed - ego.v), -3, 2)), target_speed


@register('speed_planner', 'idm')
class Idm:
    """Intelligent Driver Model (Treiber et al., 2000): reacts to what is in the path now."""

    def __init__(self, a_max=1.8, b=2.5, headway=1.4, min_gap=3.0, margin=0.3, line_gap=1.0):
        self.a, self.b, self.T, self.s0, self.margin = a_max, b, headway, min_gap, margin
        self.line_gap = line_gap                          # to a stop line, see decision.py

    def plan(self, ego, path, objects, target_speed):
        # Too fast for the target speed: brake gently. The formula alone would slam on the brakes.
        free = max(1 - (ego.v / max(target_speed, 0.1)) ** 4, -self.b / self.a / 2)
        acc = self.a * free
        for _, lo, _, vo, o in blocked_intervals(ego, path, objects, [0.0], self.margin):
            gap = max(lo, 0.1)
            s0 = self.line_gap if o.label == 'stop' else self.s0
            want = s0 + max(0, ego.v * self.T
                            + ego.v * (ego.v - vo) / (2 * np.sqrt(self.a * self.b)))
            acc = min(acc, self.a * (max(free, 0.0) - (want / gap) ** 2))
        acc = float(np.clip(acc, -7.0, self.a))
        return acc, float(max(0.0, ego.v + acc * 0.5))


@register('speed_planner', 'st_dp')
class StDp:
    """Dynamic programming on the station-time graph with predicted obstacles.

    dt = 0.5 s and dv = 0.5 m/s make every transition land on a 0.125 m station grid.
    """

    DT, DV, DS = 0.5, 0.5, 0.125

    def __init__(self, horizon=5.0, max_speed=20.0, standoff=5.0, margin=0.4, line_gap=1.5,
                 w_speed=0.5, w_accel=1.0, w_near=200.0):
        self.nt, self.nv = int(horizon / self.DT), int(max_speed / self.DV) + 1
        self.ns = int(horizon * max_speed / self.DS) + 1
        self.standoff, self.margin, self.line_gap = standoff, margin, line_gap
        self.w_speed, self.w_accel, self.w_near = w_speed, w_accel, w_near
        self.steps = np.arange(-7, 3)                     # DV / DT = 1, so -7 .. +2 m/s^2
        self.keep_graph = False           # True: remember the graph of the last cycle, to draw it
        self.graph = None

    def plan(self, ego, path, objects, target_speed):
        times = np.arange(1, self.nt + 1) * self.DT
        station = np.arange(self.ns) * self.DS
        penalty = np.zeros((self.nt, self.ns))
        for k, lo, hi, _, o in blocked_intervals(ego, path, objects, times, self.margin,
                                                self.DT / 2):
            # Grows towards the obstacle; a constant penalty would let the vehicle creep.
            standoff = self.line_gap if o.label == 'stop' else self.standoff
            depth = np.clip((station - lo) / standoff + 1, 0, 1)
            penalty[k] += self.w_near * depth * (station < hi + 0.5)
            penalty[k][(station > lo) & (station < hi)] = np.inf

        v_grid = np.arange(self.nv) * self.DV
        speed_cost = self.w_speed * (v_grid - target_speed) ** 2 * self.DT
        speed_cost[v_grid > max(target_speed, ego.v) + 0.5] = np.inf     # speed limit
        cost = np.full((self.ns, self.nv), np.inf)
        first = np.zeros((self.ns, self.nv), int)         # first step of the best plan so far
        cost[0, min(int(round(ego.v / self.DV)), self.nv - 1)] = 0.0
        came = np.zeros((self.nt, self.ns, self.nv), np.int8) if self.keep_graph else None
        for k in range(self.nt):
            new = np.full_like(cost, np.inf)
            new_first = np.zeros_like(first)
            live = np.isfinite(cost).any(0)               # speeds that can be reached by now
            for dv in self.steps:
                accel = dv * self.DV / self.DT
                for v in range(max(0, -dv), min(self.nv, self.nv - dv)):
                    v2 = v + dv
                    if not live[v] or speed_cost[v2] == np.inf:
                        continue
                    shift = v + v2                        # (v + v2) / 2 * DT in station cells
                    c = (cost[:self.ns - shift, v] + self.w_accel * accel ** 2 * self.DT
                         + speed_cost[v2] + penalty[k, shift:])
                    better = c < new[shift:, v2]
                    new[shift:, v2][better] = c[better]
                    src = first[:self.ns - shift, v] if k else dv
                    new_first[shift:, v2][better] = src[better] if k else dv
                    if came is not None:
                        came[k, shift:, v2][better] = dv
            cost, first = new, new_first
        i = np.unravel_index(np.argmin(cost), cost.shape)
        if came is not None:
            plan, (s, v) = [], i
            for k in range(self.nt - 1, -1, -1) if np.isfinite(cost[i]) else ():
                plan.append((times[k], s * self.DS))
                old = v - came[k, s, v]
                s, v = s - old - v, old
            self.graph = {'times': times, 'station': station, 'penalty': penalty,
                          'plan': np.array([(0.0, 0.0)] + plan[::-1])}
        if not np.isfinite(cost[i]):
            return -7.0, 0.0                              # nothing is safe: brake hard
        acc = float(first[i]) * self.DV / self.DT
        return acc, float(max(0.0, ego.v + acc * self.DT))
