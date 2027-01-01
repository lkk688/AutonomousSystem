"""Download only the LiDAR and GPS/IMU part of a KITTI raw drive (no images).

  ros2 run ad_stack fetch_kitti 2011_09_30_drive_0027 --out ~/kitti

The official zip is read with HTTP range requests, so a 4.4 GB drive
becomes about 1.3 GB.

KITTI data is licensed CC BY-NC-SA 3.0: https://www.cvlibs.net/datasets/kitti/
"""
import argparse
import io
import os
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/'


class HttpFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=30) as r:
            self.size = int(r.headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        end = min(self.pos + len(buf), self.size)
        if end <= self.pos:
            return 0
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end - 1}'})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def fetch(drive, out, workers=8):
    if not re.fullmatch(r'\d{4}_\d\d_\d\d_drive_\d{4}', drive):
        raise ValueError('drive must look like 2011_09_30_drive_0027')
    url = f'{BASE}{drive}/{drive}_sync.zip'
    target = os.path.join(out, f'{drive}_lidar.zip')
    os.makedirs(out, exist_ok=True)
    calib = os.path.join(out, f'{drive[:10]}_calib.zip')
    if not os.path.exists(calib):
        urllib.request.urlretrieve(f'{BASE}{drive[:10]}_calib.zip', calib)
    if os.path.exists(target):
        return target

    def open_remote():
        return zipfile.ZipFile(io.BufferedReader(HttpFile(url), 1 << 20))
    names = [n for n in open_remote().namelist()
             if ('/velodyne_points/' in n or '/oxts/' in n) and not n.endswith('/')]

    def read_chunk(chunk):
        with open_remote() as z:
            return [(n, z.read(n)) for n in chunk]
    chunks = [names[i:i + 25] for i in range(0, len(names), 25)]
    with ThreadPoolExecutor(workers) as pool, \
            zipfile.ZipFile(target + '.part', 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for i, files in enumerate(pool.map(read_chunk, chunks)):
            for name, data in files:
                z.writestr(name, data)
            print(f'\r{min((i + 1) * 25, len(names))}/{len(names)} files', end='', flush=True)
    print()
    os.replace(target + '.part', target)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('drive')
    ap.add_argument('--out', default='.')
    args = ap.parse_args()
    print(fetch(args.drive, os.path.expanduser(args.out)))


if __name__ == '__main__':
    main()
