"""Compare traffic light detectors and classifiers on BDD100K.

  BDD_ROOT=~/bdd100k_val python3 -m ad_stack.evaluate_lights config/lights_bdd.yaml [--frames 500]

Two tables: the classifiers alone, on the labelled boxes, and detector and classifier together.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .bdd_lights import image_of, load
from .evaluate import format_table, load_config_file
from .external import build_detector, expand
from .modules.traffic_lights import STATES, crop
from .registry import build, load_plugins

LIT = STATES[:3]


def overlaps(a, b):
    """Intersection over union of boxes [N, 4] and [M, 4]."""
    side = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    shared = np.prod(np.maximum(side, 0), axis=-1)
    area = [np.prod(v[:, 2:] - v[:, :2], axis=1) for v in (a, b)]
    return shared / np.maximum(area[0][:, None] + area[1][None] - shared, 1e-9)


def f1(truth, guess, state):
    """Precision, recall and F1 of one state."""
    hit = np.sum((truth == state) & (guess == state))
    p, r = hit / max(1, np.sum(guess == state)), hit / max(1, np.sum(truth == state))
    return p, r, 2 * p * r / max(p + r, 1e-9)


def classifier_row(name, truth, guess, height, night, ms):
    lit = truth != 'unknown'
    row = {'classifier': name}
    for s in LIT:
        p, r, _ = f1(truth, guess, s)
        row[f'{s}_precision'], row[f'{s}_recall'] = 100 * p, 100 * r
    def right(mask):
        return 100 * float(np.mean(guess[mask & lit] == truth[mask & lit])) if (mask & lit).any() else np.nan
    row.update({'small<15px': right(height < 15), '15-30px': right((height >= 15) & (height < 30)),
                'large': right(height >= 30), 'night': right(night),
                'red_as_green_%': 100 * float(np.mean(guess[truth == 'red'] == 'green')), 'ms': ms})
    return row


def compare(frame, found, states, min_height, count):
    """Counts for detector and classifier together. Lights that show no colour to us and very small ones
    are neither required nor wrong."""
    boxes, truth = frame['boxes'], np.array(frame['states'])
    height = boxes[:, 3] - boxes[:, 1]
    needed = (truth != 'unknown') & (height >= min_height)
    iou = overlaps(found, boxes) if len(found) and len(boxes) else np.zeros((len(found), len(boxes)))
    taken = set()
    for i, state in enumerate(states):                     # best detection first
        free = [j for j in np.argsort(-iou[i]) if iou[i, j] > 0.3 and j not in taken]
        j = free[0] if free else None
        if j is not None:
            taken.add(j)
            count['found'] += bool(needed[j])
        if state == 'unknown' or (j is not None and not needed[j]):
            continue
        count['said', state] += 1
        if j is not None and truth[j] == state:
            count['right', state] += 1
    for s in truth[needed]:
        count['true', s] += 1


def detector_row(names, count, frames, seconds):
    row = dict(zip(('detector', 'classifier'), names))
    required = sum(count['true', s] for s in LIT)
    row['found_%'] = 100 * count['found'] / max(1, required)
    scores = []
    for s in LIT:
        p, r = (count['right', s] / max(1, count[k, s]) for k in ('said', 'true'))
        scores.append(2 * p * r / max(p + r, 1e-9))
        row.update({f'{s}_precision': 100 * p, f'{s}_recall': 100 * r})
    row.update({'mean_F1': 100 * float(np.mean(scores)), 'detector_ms': 1e3 * seconds / frames})
    return row


def main():
    from collections import Counter
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', nargs='?', default='lights_bdd.yaml')
    ap.add_argument('--frames', type=int, default=0, help='use only this many images')
    ap.add_argument('--only', nargs='*', help='names of detectors; empty: classifiers only')
    args = ap.parse_args()
    cfg = load_config_file(args.config)
    load_plugins(cfg.get('plugins'))
    frames = load(expand(cfg['root']), cfg.get('split', 'test'))
    if args.frames:
        frames = frames[::max(1, len(frames) // args.frames)][:args.frames]
    classifiers = {k: build('light_classifier', expand(v)) for k, v in cfg['classifiers'].items()}
    wanted = {k: v for k, v in cfg['detectors'].items() if args.only is None or k in args.only}
    detectors = {k: build_detector('camera_detector', v, cfg.get('plugins')) for k, v in wanted.items()}
    min_height = cfg.get('min_height', 10)
    alone = {c: [] for c in classifiers}
    spent, counts = Counter(), {(d, c): Counter() for d in detectors for c in classifiers}
    truth, height, night = [], [], []
    with ThreadPoolExecutor(4) as ex:
        ahead = 16
        queue = [ex.submit(image_of, f) for f in frames[:ahead]]
        for n, frame in enumerate(frames):
            image = queue.pop(0).result()
            if n + ahead < len(frames):
                queue.append(ex.submit(image_of, frames[n + ahead]))
            tall = frame['boxes'][:, 3] - frame['boxes'][:, 1]
            use = np.flatnonzero(tall >= min_height)
            truth += [frame['states'][i] for i in use]
            height += tall[use].tolist()
            night += [frame['night']] * len(use)
            crops = [crop(image, frame['boxes'][i]) for i in use]
            for c, model in classifiers.items():
                t = time.perf_counter()
                alone[c] += [s for s, _ in model.classify(crops)]
                spent[c] += time.perf_counter() - t
            for d, detector in detectors.items():
                t = time.perf_counter()
                dets = sorted(detector.detect(np.ascontiguousarray(image)), key=lambda v: -v.score)
                spent[d] += time.perf_counter() - t
                found = np.array([v.box for v in dets]).reshape(-1, 4)
                crops = [crop(image, b) for b in found]
                for c, model in classifiers.items():
                    compare(frame, found, [s for s, _ in model.classify(crops)], min_height, counts[d, c])
    truth, height, night = np.array(truth), np.array(height), np.array(night)
    share = Counter(truth.tolist())
    print(f'{len(frames)} images, lights of at least {min_height} pixels: '
          + ', '.join(f'{share[s]} {s}' for s in STATES))
    print(format_table([classifier_row(c, truth, np.array(g), height, night, 1e3 * spent[c] / len(truth))
                        for c, g in alone.items()], 1))
    if detectors:
        print(format_table([detector_row(k, v, len(frames), spent[k[0]]) for k, v in counts.items()], 1))


if __name__ == '__main__':
    main()
