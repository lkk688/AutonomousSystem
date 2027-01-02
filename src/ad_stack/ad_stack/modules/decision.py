"""Decision: what the traffic rules ask for, before the planners work out how to do it.

decision:  start(path, target_speed, route) once per route, then
           decide(t, ego, objects, signals) -> Decision
rule:      apply(scene, decision) adds to the decision; see `rules` below

A rule does not brake. It puts a wall across the road, and the speed planner stops in front of it like
behind a parked car. This way every rule works with every speed planner. Rules keep what they have to
remember, such as having stopped at a stop sign, per stop line.
"""
from dataclasses import dataclass, field

import numpy as np

from ..geometry import Box, FRONT, Path, REAR, WIDTH
from ..registry import build, register

SLOW = 0.5                    # slower than this counts as standing, m/s


@dataclass
class Decision:
    path: Path                # middle of the lane to follow
    speed: float              # not faster than this now
    stops: list = field(default_factory=list)       # [(s on the path, reason)]
    notes: list = field(default_factory=list)       # what else to tell, for people
    indicator: str = ''       # 'left' or 'right'

    def stop(self, s, reason):
        self.stops.append((float(s), reason))

    @property
    def reason(self):
        """The nearest stop comes first; it is the one that matters."""
        return ', '.join([r for _, r in sorted(self.stops)] + self.notes)

    def walls(self):
        """The stops as objects for the speed planner, a little early: the position is never exact."""
        out = []
        for s, _ in self.stops:
            x, y, yaw, _ = self.path.at(min(s - 0.25, self.path.length - 0.1))
            out.append(Box(float(x), float(y), float(yaw), 0.5, 3.0, label='stop'))
        return out


class Scene:
    """What the rules look at in one cycle."""

    def __init__(self, t, ego, objects, signals, path, route):
        self.t, self.ego, self.objects, self.signals = t, ego, objects, signals
        self.path, self.route, self.map = path, route, route and route.map
        self.s, self.d = path.project(ego.x, ego.y)
        self.front = self.s + FRONT
        self._lanes = None

    def braking(self, line):
        """Deceleration needed to stop there, m/s^2."""
        return self.ego.v ** 2 / (2 * max(line - self.front, 0.1))

    def light(self, lane):
        """Colour of the light at the end of a lane; '' without a light, 'unknown' if nobody sees it."""
        return lane.light and self.signals.get(lane.light, 'unknown')

    def lines(self, reach=80.0):
        """Stop lines ahead: (s, lane that ends there, junction lane behind it or None)."""
        spans = self.route.spans if self.route else ()
        for i, (name, _, end) in enumerate(spans):
            # Half a metre over the line is still at the line; further on there is no way back.
            if -0.5 < end - self.front < reach:
                after = self.map.lanes[spans[i + 1][0]] if i + 1 < len(spans) else None
                if after is None or after.junction:
                    yield end, self.map.lanes[name], after

    def on_lanes(self):
        """[(object, {lane: s})] for the objects on the road."""
        if self._lanes is None:
            self._lanes = [(o, {n: s for n, s, _ in self.map.lanes_of(o)}) for o in self.objects]
        return self._lanes

    def travel_time(self, distance, limit, accel=1.2):
        """Seconds to cover a distance when speeding up gently to a limit."""
        if distance <= 0:
            return 0.0
        v = min(self.ego.v, limit)
        ramp = (limit ** 2 - v ** 2) / (2 * accel)
        if distance < ramp:
            return (np.sqrt(v ** 2 + 2 * accel * distance) - v) / accel
        return (limit - v) / accel + (distance - ramp) / limit


@register('decision', 'none')
class NoDecision:
    """Follow the route at the target speed."""

    def start(self, path, target_speed, route=None):
        self.path, self.speed = path, target_speed

    def decide(self, t, ego, objects, signals):
        return Decision(self.path, self.speed)


@register('decision', 'rules')
class Rules:
    """Applies the rules in the list, and slows down for curves."""

    def __init__(self, rules=('traffic_light', 'stop_sign', 'give_way', 'crosswalk', 'keep_clear',
                              'lane_change', 'destination'),
                 lateral_accel=2.0, decel=1.2, stop_decel=0.8, slow_speed=4.0,
                 preview=1.0):
        self.names = list(rules)
        self.lateral_accel, self.decel, self.stop_decel = lateral_accel, decel, stop_decel
        self.slow_speed, self.preview = slow_speed, preview

    def start(self, path, target_speed, route=None):
        self.path, self.target_speed, self.route = path, target_speed, route
        self.rules = [build('rule', r) for r in self.names]
        self._limits_of = None

    def decide(self, t, ego, objects, signals):
        path = self.route.path if self.route else self.path
        scene = Scene(t, ego, objects, signals or {}, path, self.route)
        out = Decision(path, self._speed(scene))
        for rule in self.rules:
            if self.route or not getattr(rule, 'needs_map', True):
                rule.apply(scene, out)
        # Slow down early for a stop, as people do. Speed planners look only a few seconds ahead, which is enough
        # from `slow_speed` on: how to stop exactly at the line is left to them.
        for line, _ in out.stops:
            out.speed = min(out.speed, self._approach(scene, line - scene.front, self.stop_decel,
                                                      self.slow_speed))
        if self.route:
            out.path = self.route.path                       # a rule may have begun a lane change
            out.indicator = self._indicator(scene)
        return out

    def _speed(self, scene):
        """The fastest speed from which every limit ahead can still be met by braking gently."""
        path = scene.path
        if self._limits_of is not path:
            limit = np.minimum(self.target_speed,
                               np.sqrt(self.lateral_accel / np.maximum(np.abs(path.kappa), 1e-4)))
            for name, a, b in (self.route.spans if self.route else ()):
                here = (path.s >= a) & (path.s <= b)
                limit[here] = np.minimum(limit[here], self.route.map.lanes[name].speed_limit)
            self._limits_of, self._limit = path, limit
        ahead = (path.s > scene.s - 1) & (path.s < scene.s + 80)
        if not ahead.any():
            return self.target_speed
        return float(self._approach(scene, path.s[ahead] - scene.s, self.decel, self._limit[ahead]).min())

    def _approach(self, scene, distance, decel, speed=0.0):
        """The speed from which braking with `decel` leads to `speed` after a distance. The preview makes up for the
        time the car takes to react."""
        room = np.maximum(distance - self.preview * scene.ego.v, 0)
        return np.sqrt(speed ** 2 + 2 * decel * room)

    def _indicator(self, scene):
        changed = self.route.changed
        if changed and scene.s < changed[1]:
            return self.route.side
        for name, a, b in self.route.spans:
            turn = self.route.map.lanes[name].turn
            if a - 30 < scene.front and scene.s < b and abs(turn) > 0.5:
                return 'left' if turn > 0 else 'right'
        return ''


@register('rule', 'traffic_light')
class TrafficLight:
    """Stop at red, and at a light nobody sees. At yellow, stop if that is possible without braking hard;
    that is decided once, when the light changes.
    """

    def __init__(self, comfortable=3.0):
        self.comfortable, self.go = comfortable, {}          # stop line -> drive on at yellow?

    def apply(self, scene, decision):
        for s, lane, _ in scene.lines():
            colour = scene.light(lane)
            if colour != 'yellow':
                self.go.pop(lane.name, None)
            elif lane.name not in self.go:
                self.go[lane.name] = scene.ego.v > 2 and scene.braking(s) > self.comfortable
            if colour in ('red', 'unknown') or colour == 'yellow' and not self.go[lane.name]:
                decision.stop(s, f'{colour} light')


@register('rule', 'stop_sign')
class StopSign:
    """Come to a stop, wait, and let those go first who stood at the other stop signs before."""

    def __init__(self, wait=2.0, near=7.0, patience=8.0):
        self.wait, self.near, self.patience = wait, near, patience
        self.since, self.first, self.done = {}, {}, set()    # per stop line

    def apply(self, scene, decision):
        lines = [(s, lane, after) for s, lane, after in scene.lines() if lane.stop_sign]
        self.done &= {lane.name for _, lane, _ in lines}
        for s, lane, after in lines:
            name = lane.name
            if name in self.done:
                continue
            if name not in self.since:
                decision.stop(s, 'stop sign')
                if scene.ego.v < 0.3 and s - scene.front < self.near:
                    self.since[name], self.first[name] = scene.t, self._waiting(scene, lane, after)
                continue
            waited = scene.t - self.since[name]
            self.first[name] &= self._waiting(scene, lane, after)       # who has left is out
            if waited < self.wait:
                decision.stop(s, 'stop sign')
            elif self.first[name] and waited < self.patience or self._busy(scene, after):
                decision.stop(s, 'others go first')
            else:
                self.done.add(name)
                del self.since[name], self.first[name]

    def _waiting(self, scene, lane, after):
        """Ids of the objects at the other stop signs of this junction."""
        others = [n for n, v in scene.map.lanes.items() if v.stop_sign and n != lane.name and after
                  and any(scene.map.lanes[m].junction == after.junction for m in scene.map.next[n])]
        return {o.id for o, on in scene.on_lanes() for n in others
                if n in on and on[n] + o.length / 2 > scene.map.lanes[n].path.length - self.near
                and np.hypot(o.vx, o.vy) < 2.0}

    @staticmethod
    def _busy(scene, after):
        """Is anybody in the way inside the junction?"""
        ways = {n: b for n, _, b in scene.map.conflicts[after.name]} if after else {}
        return any(1.0 < on[n] < ways[n][1] + o.length / 2 for o, on in scene.on_lanes()
                   for n in ways if n in on)


@register('rule', 'give_way')
class GiveWay:
    """Enter a junction only if nobody with priority reaches the place where the ways cross at the same
    time. Covers left turns across oncoming traffic and side roads. Just before the line it is too late to
    change one's mind; then the speed planner has to avoid a collision.
    """

    def __init__(self, gap=2.0, look=40.0):
        self.gap, self.look = gap, look                      # seconds to spare; distance to the line
        self.going = set()                                   # lanes found free: now half the gap will do

    def apply(self, scene, decision):
        for s, lane, after in scene.lines(self.look):
            if after and after.name in self.going and scene.ego.v > 2 and scene.braking(s) > 3.5:
                continue
            if after and self._blocked(scene, s, after, self.gap / (1 + (after.name in self.going))):
                decision.stop(s, 'give way')
                self.going.discard(after.name)
            elif after:
                self.going.add(after.name)

    def _blocked(self, scene, line, lane, gap):
        limit = min(np.sqrt(2.0 / max(np.abs(lane.path.kappa).max(), 1e-3)), lane.speed_limit)
        for other, mine, theirs in scene.map.conflicts[lane.name]:
            if not scene.map.gives_way(lane.name, other):
                continue
            if scene.light(scene.map.approach(other)) == 'red':
                continue
            begin = scene.travel_time(line + mine[0] - scene.front, limit) - gap
            end = scene.travel_time(line + mine[1] + FRONT + REAR - scene.front, limit) + gap
            lead_in = scene.map.upstream(other)
            for o, on in scene.on_lanes():
                v = np.hypot(o.vx, o.vy)
                for name in on.keys() & lead_in.keys():
                    to = theirs[0] - on[name] + (lead_in[name] if name != other else 0) - o.length / 2
                    past = to + theirs[1] - theirs[0] + o.length
                    if past < 0 or v < SLOW and to > 0:      # has passed, or stands before it
                        continue
                    if to <= 0 and v < SLOW or max(to, 0) / v < end and past / v > begin:
                        return True
        return False


@register('rule', 'crosswalk')
class CrosswalkRule:
    """Stop for people on a crosswalk who are in the way or walking towards it."""

    def __init__(self, seconds=6.0, side=2.5):
        self.seconds, self.side = seconds, side

    def apply(self, scene, decision):
        for s, mine, walk in scene.route.crosswalks:
            line = s - walk.width / 2 - 0.5
            if not -0.5 < line - scene.front < 60:
                continue
            axis = (walk.end - walk.start) / np.linalg.norm(walk.end - walk.start)
            for o in scene.objects:
                u, off = walk.locate(o.x, o.y)
                if max(o.length, o.width) > 1.6 or off > walk.width / 2 + 1:
                    continue
                aside, v = u - mine, o.vx * axis[0] + o.vy * axis[1]
                coming = aside * v < 0 and abs(v) > 0.3 and abs(aside) / abs(v) < self.seconds
                if abs(aside) < self.side or coming:
                    decision.stop(line, 'crosswalk')
                    break


@register('rule', 'keep_clear')
class KeepClear:
    """Do not enter a junction while there is no room behind it."""

    def __init__(self, room=8.0):
        self.room = room

    def apply(self, scene, decision):
        ends = {name: b for name, _, b in scene.route.spans}
        for s, _, after in scene.lines():
            if not after:
                continue
            exit_ = ends[after.name]
            for o in scene.objects:
                if np.hypot(o.vx, o.vy) < SLOW:
                    so, do = scene.path.project(o.x, o.y)
                    if s < so - o.length / 2 < exit_ + self.room and abs(do) < WIDTH / 2 + o.width / 2:
                        decision.stop(s, 'junction blocked')
                        break


@register('rule', 'lane_change')
class LaneChange:
    """Change lanes where the route needs it, and to pass a car that stands or crawls. Waits for a gap; at
    the end of the lane it stops and goes on waiting.
    """

    def __init__(self, overtake=True, seconds=3.5, shortest=20.0, gap=1.5, behind=5.0, slow=0.5,
                 confirm=0.5, patience=3.0):
        self.overtake, self.seconds, self.gap, self.behind = overtake, seconds, gap, behind
        self.shortest = shortest                             # a sharp change makes the car swing
        self.slow = slow                                     # worth passing: this share of the limit
        self.confirm, self.since = confirm, {}               # seconds a gap has to last; lane -> time
        self.patience, self.blocked = patience, None         # seconds before going around; since when

    def apply(self, scene, decision):
        route, s, v = scene.route, scene.s, scene.ego.v
        if not route.final:                                  # also inside junctions: the path ends there
            line = min(route.window()[1], scene.path.length)
            early = line - self.shortest - 3                 # leaves room to change after a stop
            decision.stop(early if early > scene.front else max(line - 1, scene.front), 'lane change')
        if route.changed and s < route.changed[1]:
            decision.notes.append('changing lanes')
            return
        name, begin, end = route.span(s)
        if scene.map.lanes[name].junction or 0 < begin and s < begin + 5:
            return
        if route.final:
            if self.overtake:                                # the goal may come before the end of the lane
                self._pass(scene, decision, name, min(end, scene.path.length))
            return
        length = self._length(v)
        target = route.target(s)
        if target and s + length + FRONT < line and self._free(scene, target, length):
            route.change(s, length)
            decision.stops = [d for d in decision.stops if d[1] != 'lane change']
            decision.notes.append('changing lanes')

    def _length(self, v):
        """A slow car speeds up on the way, so it needs more than its speed suggests."""
        return max(self.seconds * (v + 1.5), self.shortest)

    def _pass(self, scene, decision, name, end):
        """Plan a way around a slow car, if there is a lane to do so and enough road."""
        lane = scene.map.lanes[name]
        ahead = []
        for o in scene.objects:
            so, do = scene.path.project(o.x, o.y)
            if so - o.length / 2 > scene.front and abs(do) < 1.5 and max(o.length, o.width) > 1.6:
                ahead.append((so, np.hypot(o.vx, o.vy), max(o.length, o.width)))
        if not ahead:
            self.blocked = None
            return
        so, speed, length = min(ahead)
        # Cars that stand before a stop line are a queue, not an obstacle.
        if so - scene.front > 40 or speed > self.slow * lane.speed_limit or end - so < 40:
            self.blocked = None
            return
        self.blocked = scene.t if self.blocked is None else self.blocked
        for other in scene.map.beside[name].values():
            try:
                lanes = scene.map.find_route(other, scene.route.lanes[-1])
            except ValueError:
                continue
            free = self._free(scene, other, self._length(scene.ego.v))
            if free and scene.t - self.blocked >= self.patience:      # it may only have paused
                scene.route.detour(other, lanes)
                return
            # Wait far enough behind it to get out again.
            decision.stop(so - length / 2 - 15, 'waiting to pass')

    def _free(self, scene, target, length):
        """Has there been room for some time? The tracker may need a moment to see a car."""
        if not self._room(scene, target, length):
            self.since.pop(target, None)
            return False
        return scene.t - self.since.setdefault(target, scene.t) >= self.confirm

    def _room(self, scene, target, length):
        """Is there room in the target lane, now and at the end of the change?"""
        lane, v = scene.map.lanes[target], scene.ego.v
        me = lane.path.project(scene.ego.x, scene.ego.y)[0]
        lead_in = scene.map.upstream(target, 60.0)
        offset = {n: -d for n, d in lead_in.items()}         # from s on that lane to s on the target lane
        after = lane.path.length
        leg = scene.route.legs[1] if len(scene.route.legs) > 1 else []
        for n in leg[leg.index(target) + 1:] if target in leg else ():     # the target lane goes on there
            offset[n] = after
            after += scene.map.lanes[n].path.length
        for o, on in scene.on_lanes():
            for name in on.keys() & offset.keys():
                so = on[name] + offset[name]
                vo, half = np.hypot(o.vx, o.vy), o.length / 2
                front, rear = so - half - me - FRONT, me - REAR - so - half
                if front > 0:
                    if front < 5 + max(0, v - vo) * length / max(v, 3.0) + self.gap * max(0, v - vo):
                        return False
                elif rear < self.behind + self.gap * vo * (vo > v) + 3 * max(0, vo - v):
                    return False
        return True


@register('rule', 'destination')
class Destination:
    """Stop at the goal."""

    def apply(self, scene, decision):
        if scene.route.final and scene.path.length - scene.front < 80:
            decision.stop(scene.path.length - 1.0, 'destination')
