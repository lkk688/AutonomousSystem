"""Run a model in another Python environment.

Research models need conflicting versions of PyTorch and other libraries. A model whose config has
a `python` entry therefore runs in a child process with that interpreter:

  model: {name: streampetr, python: ${AD_MMDET3D_PYTHON}, params: {...}}

Frames and results are dicts of NumPy arrays, numbers and strings, sent through pipes as .npz data
without pickling. The other environment needs only NumPy, SciPy and PyYAML besides the model.
"""
import io
import json
import os
import struct
import subprocess
import sys
import traceback

import numpy as np

from .registry import build, load_plugins


def expand(value):
    """Replace ${NAME} in all strings of a config; a missing variable is an error."""
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str):
        out = os.path.expanduser(os.path.expandvars(value))
        if '${' in out:
            raise ValueError(f'Environment variable in "{value}" is not set')
        return out
    return value


def send(stream, data):
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in data.items()})
    body = buf.getbuffer()
    stream.write(struct.pack('<Q', len(body)))
    stream.write(body)
    stream.flush()


def receive(stream):
    head = stream.read(8)
    if len(head) < 8:
        raise EOFError
    size = struct.unpack('<Q', head)[0]
    with np.load(io.BytesIO(stream.read(size)), allow_pickle=False) as z:
        return {k: z[k].item() if z[k].ndim == 0 else z[k] for k in z.files}


class RemoteModel:
    """Same interface as a local model: run(frame) -> dict."""

    def __init__(self, spec, plugins=()):
        # The child gets its own pipes, so that anything it prints cannot corrupt the data.
        to_child, self._out = os.pipe()
        self._in, from_child = os.pipe()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = {**os.environ, 'PYTHONPATH': os.pathsep.join(
            [root] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p])}
        self.name = spec['name']
        self.process = subprocess.Popen(
            [spec['python'], '-m', 'ad_stack.external', str(to_child), str(from_child),
             json.dumps({'name': spec['name'], 'params': spec.get('params') or {}}),
             json.dumps(list(plugins or ()))], pass_fds=(to_child, from_child), env=env)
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


def build_model(spec, plugins=()):
    """Create a surround model here, or in a child process if the spec names an interpreter."""
    spec = expand(spec if isinstance(spec, dict) else {'name': spec})
    if spec.get('python'):
        return RemoteModel(spec, plugins)
    load_plugins(plugins)
    from .modules import surround  # noqa: F401
    return build('surround_model', spec)


def main():
    data_in, data_out = os.fdopen(int(sys.argv[1]), 'rb'), os.fdopen(int(sys.argv[2]), 'wb')
    try:
        load_plugins(json.loads(sys.argv[4]))
        from .modules import surround  # noqa: F401
        model = build('surround_model', json.loads(sys.argv[3]))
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
            result = model.run(frame)
        except Exception:
            result = {'_error': traceback.format_exc()}
        send(data_out, result)


if __name__ == '__main__':
    main()
