"""Latitude and longitude to metres around an origin (WGS84): x east, y north, z up. Good for some 10 km."""
import numpy as np

A, E2 = 6378137.0, 0.00669437999014


class LocalFrame:

    def __init__(self, lat, lon, alt=0.0):
        self.origin = np.array([lat, lon, alt], float)
        q = 1 - E2 * np.sin(np.radians(lat)) ** 2
        self.north = A * (1 - E2) / q ** 1.5                    # radii of curvature
        self.east = A / np.sqrt(q) * np.cos(np.radians(lat))

    def to_local(self, lat, lon, alt=0.0):
        d = np.array([lat, lon, alt]) - self.origin
        return np.array([np.radians(d[1]) * self.east, np.radians(d[0]) * self.north, d[2]])

    def to_earth(self, x, y, z=0.0):
        return self.origin + [np.degrees(y / self.north), np.degrees(x / self.east), z]
