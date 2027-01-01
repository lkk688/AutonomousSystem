"""Traffic lights of the BDD100K validation images, which are labelled with their colour.

Get them from https://huggingface.co/datasets/dgural/bdd100k (samples.json and data/, for teaching and
research only). Half of the images are for training, the others for testing. Images whose names begin alike
may come from the same drive, so they stay together.
"""
import json
import os

import cv2
import numpy as np

COLOURS = {'R': 'red', 'Y': 'yellow', 'G': 'green', 'NA': 'unknown'}


def _drive(sample):
    return os.path.basename(sample['filepath']).split('-')[0]


def load(root, split='test'):
    """[{'file', 'night', 'boxes' [N, 4] in pixels, 'states'}]. 'unknown' are lights seen from the side or
    behind, for pedestrians, or switched off."""
    root = os.path.expanduser(os.path.expandvars(root))
    with open(os.path.join(root, 'samples.json')) as f:
        samples = sorted(json.load(f)['samples'], key=lambda s: s['filepath'])
    drives = sorted({_drive(s) for s in samples})
    wanted = set(drives[{'train': 0, 'test': 1}[split]::2])
    out = []
    for s in samples:
        if _drive(s) not in wanted:
            continue
        lights = [d for d in s['detections']['detections'] if d['label'] == 'traffic light']
        size = s['metadata']['width'], s['metadata']['height']
        boxes = np.array([d['bounding_box'] for d in lights], float).reshape(-1, 4) * np.tile(size, 2)
        boxes[:, 2:] += boxes[:, :2]
        out.append({'file': os.path.join(root, s['filepath']), 'boxes': boxes,
                    'night': (s.get('timeofday') or {}).get('label') == 'night',
                    'states': [COLOURS[d['trafficLightColor']] for d in lights]})
    return out


def image_of(frame):
    image = cv2.imread(frame['file'])
    if image is None:
        raise FileNotFoundError(frame['file'])
    return image[..., ::-1]
