"""Run a model in another Python environment.

Research models need conflicting versions of PyTorch and other libraries. A model whose config has
a `python` entry therefore runs in a child process with that interpreter:

  model: {name: streampetr, python: ${AD_MMDET3D_PYTHON}, params: {...}}

The same entry works for `detector3d`, `camera_detector` and `lane_detector`.

Frames and results are dicts of NumPy arrays, numbers and strings, sent through pipes as a short
JSON header followed by the raw array data. Nothing is pickled. The other environment needs only NumPy,
SciPy and PyYAML besides the model.
"""
import fcntl
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import traceback
from dataclasses import fields

import numpy as np

from .geometry import Box
from .registry import build, load_plugins


def expand(value):
    """Replace ${NAME} in all strings of a config; a missing variable is an error.
    ${NAME:-text} gives the text instead, which may be empty."""
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str):
        out = re.sub(r'\$\{(\w+):-([^}]*)\}', lambda m: os.environ.get(m[1]) or m[2], value)
        out = os.path.expanduser(os.path.expandvars(out))
        if '${' in out:
            raise ValueError(f'Environment variable in "{value}" is not set')
        return out
    return value


def send(stream, data):
    arrays = [(k, np.ascontiguousarray(v).reshape(np.shape(v))) for k, v in data.items()]
    for k, a in arrays:
        if a.dtype.hasobject:
            raise TypeError(f'"{k}" is not an array of numbers or a string')
    head = json.dumps([(k, a.dtype.str, a.shape) for k, a in arrays]).encode()
    stream.write(struct.pack('<Q', len(head)) + head)
    for _, a in arrays:
        if a.nbytes:
            stream.write(a.reshape(-1).view(np.uint8))
    stream.flush()


def _fill(stream, size):
    data = bytearray(size)
    view, n = memoryview(data), 0
    while n < size:
        got = stream.readinto(view[n:])
        if not got:
            raise EOFError
        n += got
    return data


def receive(stream):
    out = {}
    size = struct.unpack('<Q', _fill(stream, 8))[0]
    for key, dtype, shape in json.loads(bytes(_fill(stream, size))):
        dtype = np.dtype(dtype)
        n = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        a = np.frombuffer(_fill(stream, n), dtype).reshape(shape)
        out[key] = a.item() if a.ndim == 0 else a
    return out


def _pipe():
    """A pipe with a 1 MB buffer: images arrive in fewer pieces."""
    ends = os.pipe()
    try:
        fcntl.fcntl(ends[1], getattr(fcntl, 'F_SETPIPE_SZ', 1031), 1 << 20)
    except OSError:
        pass                                               # the default size also works
    return ends


class RemoteModel:
    """Same interface as a local model: run(frame) -> dict."""

    def __init__(self, spec, plugins=(), category='surround_model'):
        # The child gets its own pipes, so that anything it prints cannot corrupt the data.
        to_child, self._out = _pipe()
        self._in, from_child = _pipe()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # ROS puts its own libraries on PYTHONPATH. They belong to another Python version, so only
        # other folders, such as those with plugins, are passed on.
        path = [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep)
                if p and os.path.basename(p.rstrip('/')) not in ('site-packages', 'dist-packages')]
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join([root] + path)}
        # Likewise libraries inside the Python packages of another environment: NVIDIA's images
        # list those of their own PyTorch.
        if 'LD_LIBRARY_PATH' in env:
            python = os.path.abspath(shutil.which(spec['python']) or spec['python'])
            own = os.path.dirname(os.path.dirname(python)) + os.sep
            env['LD_LIBRARY_PATH'] = os.pathsep.join(
                p for p in env['LD_LIBRARY_PATH'].split(os.pathsep) if p.startswith(own)
                or not {'site-packages', 'dist-packages'} & set(p.split(os.sep)))
        self.name = spec['name']
        self.process = subprocess.Popen(
            [spec['python'], '-m', 'ad_stack.external', str(to_child), str(from_child),
             json.dumps({'name': spec['name'], 'params': spec.get('params') or {}}),
             json.dumps(list(plugins or ())), category], pass_fds=(to_child, from_child), env=env)
        os.close(to_child)
        os.close(from_child)
        self._out, self._in = os.fdopen(self._out, 'wb'), os.fdopen(self._in, 'rb')
        self._reply()                                      # wait until the model is loaded

    def _reply(self):
        try:
            answer = receive(self._in)
        except EOFError:
            raise RuntimeError(f'{self.name}: the model process ended with code '
                               f'{self.process.wait()}; see its output above') from None
        if '_error' in answer:
            raise RuntimeError(f'{self.name} failed in its own environment:\n{answer["_error"]}')
        return answer

    def run(self, frame):
        send(self._out, frame)
        return self._reply()

    def close(self):
        if self.process.poll() is None:
            self._out.close()                              # end of input stops the child
            try:
                self.process.wait(20)
            except subprocess.TimeoutExpired:
                self.process.kill()


class RemoteDetector(RemoteModel):
    """detect(points or image) -> list of Box, Detection2D or Lane, computed in the child process."""

    def detect(self, data):
        return _unpack(self.run({'data': data}))


def _pack(items):
    """A list of equal dataclass objects as one array per field."""
    if not items:
        return {}
    if type(items[0]).__name__ == 'Lane':
        return {'_type': 'Lane', 'points': np.concatenate([i.points for i in items]),
                'size': np.array([len(i.points) for i in items]),
                'score': np.array([i.score for i in items], float)}
    return {'_type': type(items[0]).__name__,
            **{f.name: np.array([getattr(b, f.name) for b in items]) for f in fields(items[0])
               if f.name != 'future'}}                     # detectors do not predict


def _unpack(data):
    if not data:
        return []
    from .modules.camera import Detection2D
    from .modules.lanes import Lane
    if data['_type'] == 'Lane':                            # lines differ in length
        points = np.split(data['points'], np.cumsum(data['size'])[:-1])
        return [Lane(p, float(s)) for p, s in zip(points, data['score'])]
    kind = {'Box': Box, 'Detection2D': Detection2D}[data.pop('_type')]
    return [kind(**{k: v[i].item() if v.ndim == 1 else v[i] for k, v in data.items()})
            for i in range(len(next(iter(data.values()))))]


def build_detector(category, spec, plugins=()):
    """Create a detector3d, camera_detector or lane_detector here or, if the spec names an
    interpreter, in a child process."""
    spec = expand(spec if isinstance(spec, dict) else {'name': spec})
    if spec.get('python'):
        return RemoteDetector(spec, plugins, category)
    return build(category, spec)


def build_model(spec, plugins=()):
    """Create a surround model here, or in a child process if the spec names an interpreter."""
    spec = expand(spec if isinstance(spec, dict) else {'name': spec})
    if spec.get('python'):
        return RemoteModel(spec, plugins)
    load_plugins(plugins)
    from .modules import surround  # noqa: F401
    return build('surround_model', spec)


def main():
    signal.signal(signal.SIGINT, signal.SIG_IGN)           # Ctrl-C: the parent closes the pipe
    data_in, data_out = os.fdopen(int(sys.argv[1]), 'rb'), os.fdopen(int(sys.argv[2]), 'wb')
    try:
        load_plugins(json.loads(sys.argv[4]))
        from . import modules  # noqa: F401
        from .modules import surround  # noqa: F401
        model = build(sys.argv[5], json.loads(sys.argv[3]))
        run = (model.run if sys.argv[5] == 'surround_model'
               else lambda frame: _pack(model.detect(frame['data'])))
    except BaseException:
        send(data_out, {'_error': traceback.format_exc()})
        raise SystemExit(1) from None
    send(data_out, {'ready': True})
    while True:
        try:
            frame = receive(data_in)
        except EOFError:
            return
        try:
            result = run(frame)
        except Exception:
            result = {'_error': traceback.format_exc()}
        send(data_out, result)


if __name__ == '__main__':
    main()
