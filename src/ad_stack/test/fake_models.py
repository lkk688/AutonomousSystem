"""Stands in for the large networks, which need weights and a GPU."""
import numpy as np

from ad_stack.registry import register


@register('surround_model', 'fake')
class OneCarAhead:
    def run(self, frame):
        return {'boxes': np.array([[0, 12, -1, 4, 2, 1.6, np.pi / 2, 0, 5.0]]), 'scores': np.array([0.9]),
                'labels': np.array([0])}
