"""Records drives in CARLA as data for our evaluators.

  python -m ad_stack.carla_record OUT --rig mkz+nuscenes --town Town10HD_Opt --weather ClearNoon --frames 200 --seed 1

One folder per drive: meta.json (rig, calibration), motion.npz (IMU, wheels, GNSS, true poses), frames/00000.npz (LiDAR,
radar, objects) and images/<camera>/00000.jpg for each n-th frame. carla_data.py reads it.
"""
import argparse
import json
import os
import time

import numpy as np

from .carla_world import CarlaWorld


def inside(points, box, pose, margin=0.1, ground=0.25):
    """How many points [N, 3+] in the axes of the car hit a box in the map, without the road under it."""
    p = points[:, :3] @ pose[:3, :3].T + pose[:3, 3] - [box.x, box.y, box.z]
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    x, y = p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c
    return int(((np.abs(x) < box.length / 2 + margin) & (np.abs(y) < box.width / 2 + margin)
                & (p[:, 2] < box.height / 2 + margin) & (p[:, 2] > ground - box.height / 2)).sum())


def record(out, rig, town, weather, frames, seed, every=5, vehicles=40, walkers=30, port=None, tm_port=8000):
    from PIL import Image
    with CarlaWorld(rig, town, port=port, weather=weather, seed=seed, every=every, tm_port=tm_port) as world:
        places, rng = world.map.get_spawn_points(), np.random.default_rng(seed)
        for _ in range(8):
            world.start(places[int(rng.integers(len(places)))])
            found = world.add_traffic(vehicles, walkers)
            world.car.set_autopilot(True, world.traffic.get_port())
            world.traffic.ignore_lights_percentage(world.car, 100)        # keep moving: there is more to see
            begin = world.pose()
            for _ in range(20):
                world.idle()
            way = np.linalg.inv(begin) @ world.pose()
            if np.hypot(*way[:2, 3]) > 5 and abs(way[2, 3]) < 20 and found[0] >= vehicles / 4:
                break
            world.clear()                                                 # stuck, or an empty place: try another
        else:
            raise RuntimeError('Found no place to drive')
        os.makedirs(f'{out}/frames', exist_ok=True)
        for c in world.rig.cameras:
            os.makedirs(f'{out}/images/{c.name}', exist_ok=True)
        meta = {'rig': rig, 'town': town, 'weather': weather, 'seed': seed, 'frame': world.frame, 'every': every,
                'lidars': [{'name': x.name, 'model': x.model, 'pose': x.pose.tolist()} for x in world.rig.lidars],
                'cameras': {c.name: {'K': c.K.tolist(), 'pose': c.optical.tolist(), 'size': c.size}
                            for c in world.rig.cameras},
                'imu': world.rig.imu.tolist(), 'gnss': world.rig.gnss.tolist()}
        motion = {k: [] for k in ('imu', 'wheels', 'gnss', 'pose', 'time', 'steps', 'step_time')}
        begin, parked = time.time(), {}
        for k in range(frames):
            f = world.step()
            if k % 20 == 0:
                parked.update(world.parked())                # large maps load what is near
            boxes = [b for b in f.objects if np.hypot(b.x - f.pose[0, 3], b.y - f.pose[1, 3]) < 80]
            poses = np.stack([T for _, T in f.steps])
            step = np.searchsorted([t for t, _ in f.steps], f.times - 1e-6)
            # Points where the car was at the end of the frame
            back = np.linalg.inv(f.pose) @ poses
            still = np.einsum('nij,nj->ni', back[step, :3, :3], f.points[:, :3]) + back[step, :3, 3]
            np.savez_compressed(
                f'{out}/frames/{k:05d}.npz', points=f.points.astype(np.float32), step=step.astype(np.uint8),
                boxes=np.array([[b.x, b.y, b.z, b.length, b.width, b.height, b.yaw, b.vx, b.vy, b.id] for b in boxes]
                               ).reshape(-1, 10), labels=np.array([b.label for b in boxes], 'U16'),
                hits=np.array([inside(still, b, f.pose) for b in boxes], int),
                **{'radar_' + n.replace('/', '_'): v.astype(np.float32) for n, v in f.radars.items()})
            for name, image in f.images.items():
                Image.fromarray(image).save(f'{out}/images/{name}/{k:05d}.jpg', quality=92)
            motion['imu'] += [np.r_[t, w, a] for t, w, a in f.imu]
            motion['wheels'] += f.wheels
            motion['gnss'].append(np.r_[f.gnss[0], f.gnss[1]])
            motion['pose'].append(f.pose)
            motion['time'].append(f.time)
            motion['steps'] += list(poses)
            motion['step_time'] += [t for t, _ in f.steps]
        meta['parked'] = list(parked.values())
        np.savez(f'{out}/motion.npz', **{k: np.array(v) for k, v in motion.items()})
        with open(f'{out}/meta.json', 'w') as file:                    # last: marks a complete drive
            json.dump(meta, file)
        print(f'{out}: {found[0]} cars, {found[1]} people, {frames} frames,'
              f' {(time.time() - begin) / frames:.2f} s each', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--rig', default='mkz+nuscenes')
    ap.add_argument('--town', default='Town10HD_Opt')
    ap.add_argument('--weather', default='ClearNoon')
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--every', type=int, default=5, help='pictures in each n-th frame')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--vehicles', type=int, default=40)
    ap.add_argument('--walkers', type=int, default=30)
    ap.add_argument('--port', type=int)
    ap.add_argument('--tm-port', type=int, default=8000)
    a = ap.parse_args()
    record(a.out, a.rig, a.town, a.weather, a.frames, a.seed, a.every, a.vehicles, a.walkers, a.port, a.tm_port)
    os._exit(0)                                          # CARLA's client may crash while Python shuts down


if __name__ == '__main__':
    main()
