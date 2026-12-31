"""Camera object detection.

camera_detector: detect(image[H, W, 3] RGB) -> list of Detection2D
"""
from dataclasses import dataclass

import numpy as np

from ..registry import register

# COCO category ids of road users.
COCO = {1: 'Pedestrian', 2: 'Bicycle', 3: 'Car', 4: 'Motorcycle', 6: 'Bus', 8: 'Truck'}


@dataclass
class Detection2D:
    label: str
    score: float
    box: np.ndarray                        # x1, y1, x2, y2 in pixels


def merge_riders(dets):
    """COCO has no cyclist class: join a person with the bicycle below into one Cyclist."""
    out = [d for d in dets if d.label not in ('Pedestrian', 'Bicycle')]
    people = [d for d in dets if d.label == 'Pedestrian']
    bikes = sorted((d for d in dets if d.label == 'Bicycle'), key=lambda d: -d.score)
    for b in bikes:
        def shared(p):                     # fraction of the bicycle's width below the person
            w = min(p.box[2], b.box[2]) - max(p.box[0], b.box[0])
            above = p.box[1] < b.box[1] and p.box[3] > b.box[1]
            return w / (b.box[2] - b.box[0]) if above else 0.0
        rider = max(people, key=shared, default=None)
        if rider is not None and shared(rider) > 0.3:
            people.remove(rider)
            box = np.r_[np.minimum(rider.box[:2], b.box[:2]), np.maximum(rider.box[2:], b.box[2:])]
            out.append(Detection2D('Cyclist', max(rider.score, b.score), box))
    return out + people


@register('camera_detector', 'none')
class NoCamera:
    def detect(self, image):
        return []


@register('camera_detector', 'rfdetr')
class RfDetr:
    """RF-DETR, a real-time detection transformer trained on COCO (Apache 2.0 weights)."""

    def __init__(self, size='small', threshold=0.2, device=None):
        import rfdetr
        models = {'nano': 'RFDETRNano', 'small': 'RFDETRSmall', 'medium': 'RFDETRMedium',
                  'large': 'RFDETRLarge'}
        if size not in models:
            raise ValueError(f'rfdetr size must be one of {sorted(models)}')
        self.model = getattr(rfdetr, models[size])(**({'device': device} if device else {}))
        self.threshold = threshold

    def detect(self, image):
        d = self.model.predict(np.ascontiguousarray(image), threshold=self.threshold)
        dets = [Detection2D(COCO[int(c)], float(s), np.asarray(b, float))
                for b, s, c in zip(d.xyxy, d.confidence, d.class_id) if int(c) in COCO]
        return merge_riders(dets)
