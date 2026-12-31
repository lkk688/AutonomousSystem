"""Train CenterPoint on the KITTI training split.

  KITTI_ROOT=~/kitti python3 -m ad_stack.nn.train_centerpoint --out runs/centerpoint

Checks the pipeline in a few minutes by overfitting some frames: --frames 16 --epochs 150
--no-augment. A full run takes 80 epochs. Interrupted runs continue from last.pth.

Use --beams 64 32 16 to train for sparser sensors: each sample keeps a random share of the lasers.
"""
import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..kitti_object import Calibration, KittiObject
from ..modules.detection3d import CLASS_NAMES, PillarDetector
from ..rotated import overlap_matrix
from . import centerpoint

BEV = [0, 1, 3, 4, 6]
SAMPLES = {0: 15, 1: 10, 2: 10}                            # objects per class after pasting


def frame_boxes(data, i):
    labels = [x for x in data.labels(i) if x.type in CLASS_NAMES]
    boxes = np.array([[x.box.x, x.box.y, x.box.z, x.box.length, x.box.width, x.box.height,
                       x.box.yaw] for x in labels]).reshape(-1, 7)
    return boxes, np.array([CLASS_NAMES.index(x.type) for x in labels], int)


def scan(data, i):
    return data.scan(i, Calibration(data._path('calib', i, 'txt')))


def inside(points, b, margin=0.0):
    c, s = np.cos(b[6]), np.sin(b[6])
    d = points[:, :3] - b[:3]
    u, v = d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c
    half = b[3:6] / 2 + margin
    return (np.abs(u) < half[0]) & (np.abs(v) < half[1]) & (np.abs(d[:, 2]) < half[2])


def _objects(root, split, frames, i):
    data = KittiObject(root, split, frames, images=False)
    points, (boxes, labels) = scan(data, i), frame_boxes(data, i)
    out = []
    for b, c in zip(boxes, labels):
        p = points[inside(points, b)]
        if len(p) >= 5:
            out.append((int(c), b, p))
    return out


class Training(Dataset):
    """Augmented KITTI frames. The database holds every labelled object with its points."""

    def __init__(self, root, frames, database, augment, beams=(64,)):
        self.data = KittiObject(root, 'train', frames, images=False)
        self.db, self.augment, self.beams = database, augment, beams

    def __len__(self):
        return len(self.data)

    def paste_objects(self, points, boxes, labels, rng):
        """Copy objects from other frames into free space (Yan et al., SECOND, 2018)."""
        new = []
        for c, wanted in SAMPLES.items():
            pool = self.db[c]
            for _ in range(max(0, wanted - int((labels == c).sum()))):
                b, p = pool[rng.integers(len(pool))]
                if overlap_matrix(b[None, BEV], boxes[:, BEV]).sum() == 0:
                    boxes, labels = np.vstack([boxes, b]), np.r_[labels, c]
                    new.append((b, p))
        for b, _ in new:
            points = points[~inside(points, b, 0.1)]
        return np.vstack([points] + [p for _, p in new]), boxes, labels

    def __getitem__(self, i):
        points, (boxes, labels) = scan(self.data, i), frame_boxes(self.data, i)
        if self.augment:
            rng = np.random.default_rng()
            points, boxes, labels = self.paste_objects(points, boxes, labels, rng)
            step = 64 // int(rng.choice(self.beams))
            points, boxes = points[points[:, 4] % step == 0], boxes.copy()
            if rng.random() < 0.5:
                points[:, 1], boxes[:, 1], boxes[:, 6] = -points[:, 1], -boxes[:, 1], -boxes[:, 6]
            a, scale = rng.uniform(-np.pi / 4, np.pi / 4), rng.uniform(0.95, 1.05)
            R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            points[:, :2], boxes[:, :2] = points[:, :2] @ R, boxes[:, :2] @ R
            boxes[:, 6] += a
            points[:, :3] *= scale
            boxes[:, :6] *= scale
        pillars, cell = PillarDetector.pillars(PillarDetector, points)
        return pillars, cell, *centerpoint.targets(boxes, labels)


def collate(items):
    n = PillarDetector.NX * PillarDetector.NY
    pillars = np.concatenate([x[0] for x in items])
    cell = np.concatenate([x[1] + k * n for k, x in enumerate(items)])
    rest = [np.stack([x[k] for x in items]) for k in (2, 3, 4)]
    return [torch.from_numpy(x) for x in (pillars, cell, *rest)]


def build_database(root, frames, path, workers):
    if os.path.exists(path):
        with open(path, 'rb') as f:                        # written by this script
            return pickle.load(f)
    n = len(KittiObject(root, 'train', frames, images=False))
    db = {c: [] for c in SAMPLES}
    with ProcessPoolExecutor(workers) as pool:
        for objects in pool.map(partial(_objects, root, 'train', frames), range(n), chunksize=16):
            for c, b, p in objects:
                db[c].append((b, p))
    with open(path + '.tmp', 'wb') as f:
        pickle.dump(db, f)
    os.replace(path + '.tmp', path)
    return db


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='runs/centerpoint')
    ap.add_argument('--root', default=None, help='default: $KITTI_ROOT')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--frames', type=int, default=None, help='use only this many frames')
    ap.add_argument('--beams', type=int, nargs='+', default=[64], choices=[64, 32, 16])
    ap.add_argument('--no-augment', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = device == 'cuda' and torch.cuda.is_bf16_supported(including_emulation=False)

    db = None
    if not args.no_augment:
        db = build_database(args.root, args.frames, os.path.join(args.out, 'objects.pkl'),
                            args.workers)
        print('database:', {CLASS_NAMES[c]: len(v) for c, v in db.items()}, flush=True)
    data = Training(args.root, args.frames, db, not args.no_augment, args.beams)
    loader = DataLoader(data, args.batch, shuffle=True, drop_last=True, collate_fn=collate,
                        num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)
    model = centerpoint.CenterPoint().to(device)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=0.01, betas=(0.95, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(loader),
                                                pct_start=0.4, div_factor=10)
    last, start = os.path.join(args.out, 'last.pth'), 0
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ck['model_state'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        start = ck['epoch']
        print(f'resuming after epoch {start}', flush=True)

    for epoch in range(start, args.epochs):
        model.train()
        t0, total = time.time(), torch.zeros(3, device=device)
        for batch in loader:
            pillars, cell, heat_t, reg_t, mask = (x.to(device, non_blocking=True) for x in batch)
            with torch.autocast(device, torch.bfloat16, enabled=amp):
                heat, reg = model.raw(pillars, cell, len(mask))
            value, focal, l1 = centerpoint.loss(heat, reg, heat_t, reg_t, mask)
            opt.zero_grad(set_to_none=True)
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if not torch.isfinite(norm):
                raise FloatingPointError(f'training diverged in epoch {epoch + 1}')
            opt.step()
            sched.step()
            total += torch.stack([value.detach(), focal, l1])
        v, f, r = (total / len(loader)).tolist()
        print(f'epoch {epoch + 1}/{args.epochs} loss {v:.3f} heat {f:.3f} reg {r:.3f} '
              f'lr {opt.param_groups[0]["lr"]:.1e} {time.time() - t0:.0f} s', flush=True)
        torch.save({'epoch': epoch + 1, 'model_state': model.state_dict(),
                    'optimizer': opt.state_dict(), 'scheduler': sched.state_dict()}, last + '.tmp')
        os.replace(last + '.tmp', last)
    final = os.path.join(args.out, 'centerpoint_kitti.pth')
    torch.save({'model_state': model.state_dict()}, final)
    print(f'Wrote {final}', flush=True)


if __name__ == '__main__':
    main()
