"""Multi-LiDAR rigs described in config/rigs.yaml."""
import os
from dataclasses import dataclass

import numpy as np
import yaml

from . import se3

ELEVATIONS = {
    'VLP_16': np.arange(-15, 16, 2.0),
    # Uneven spacing: dense near the horizon. Approximate values, for simulation only.
    'VLP_32': np.r_[-25, -15.6, -11.3, -8.8, -7.3, -6.1, np.arange(-5.3, 1.8, 0.333), 2.3, 3.3,
                    4.7, 7, 10.3, 15][:32],
    'PANDAR_40': np.r_[-16, -13, np.arange(-10, -6, 1.0), np.arange(-6, 2.01, 0.333),
                       np.arange(3, 8, 1.0)],
    'HDL_32': np.linspace(-30.67, 10.67, 32),
}
MAX_RANGE = {'VLP_16': 80.0, 'VLP_32': 100.0, 'PANDAR_40': 100.0, 'HDL_32': 80.0}


@dataclass
class Lidar:
    name: str
    model: str
    pose: np.ndarray           # LiDAR frame -> vehicle frame (rear axle, on the ground)
    topic: str
    port: int = 0

    @property
    def elevations(self):
        return ELEVATIONS[self.model]

    @property
    def max_range(self):
        return MAX_RANGE[self.model]


def config_path(name):
    """Find a file from config/, in the source tree or in the installed package."""
    local = os.path.join(os.path.dirname(__file__), '..', 'config', name)
    if os.path.exists(local):
        return local
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory('ad_stack'), 'config', name)


def load_rig(name):
    with open(config_path('rigs.yaml')) as f:
        rigs = yaml.safe_load(f)
    if name not in rigs:
        raise ValueError(f'Unknown rig "{name}". Available: {sorted(rigs)}')
    rig = rigs[name]
    mount = se3.from_rpy(*rig['mount'])
    return [Lidar(n, c['model'], mount @ se3.from_rpy(*c['pose']), c.get('topic', f'/{n}/points'),
                  c.get('port', 0)) for n, c in rig['lidars'].items()]
