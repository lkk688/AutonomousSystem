"""TensorRT without PyTorch, for small machines such as the Jetson Orin Nano.

Build an engine on the machine that will run it, from an ONNX file with inputs of any length V:

  python3 -m ad_stack.nn.trt pointpillars.onnx pointpillars.engine --dynamic 100 6000 12000
"""
import argparse
import ctypes

import numpy as np
import tensorrt as trt


class _Cuda:
    """The few CUDA calls needed here."""

    def __init__(self):
        for name in ('libcudart.so', 'libcudart.so.12', 'libcudart.so.13'):
            try:
                self.lib = ctypes.CDLL(name)
                return
            except OSError:
                pass
        raise OSError('libcudart.so not found; add the CUDA lib folder to LD_LIBRARY_PATH')

    def __call__(self, name, *args):
        code = getattr(self.lib, 'cuda' + name)(*args)
        if code:
            raise RuntimeError(f'cuda{name} failed with error {code}')

    def shared(self, shape, dtype):
        """An array in page-locked memory, which CPU and GPU both use without a copy."""
        address, size = ctypes.c_void_p(), max(1, int(np.prod(shape))) * np.dtype(dtype).itemsize
        self('HostAlloc', ctypes.byref(address), ctypes.c_size_t(size), ctypes.c_uint(0))
        memory = (ctypes.c_uint8 * size).from_address(address.value)
        return np.frombuffer(memory, dtype, int(np.prod(shape))).reshape(shape), address.value


class Engine:
    """engine.run(name=array, ...) -> list of arrays. They are overwritten by the next run."""

    def __init__(self, path):
        with open(path, 'rb') as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'{path} does not fit this GPU or TensorRT {trt.__version__}; '
                               'build it again on this machine')
        self.context, self.cuda = self.engine.create_execution_context(), _Cuda()
        if self.context is None:
            raise MemoryError('Not enough GPU memory for the engine. On a Jetson the file cache may '
                              'fill it: sudo sysctl vm.drop_caches=3')
        self.stream = ctypes.c_void_p()
        self.cuda('StreamCreate', ctypes.byref(self.stream))
        self.buffers, self.inputs, self.outputs = {}, [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            shape = self.max_shape(name) if is_input else tuple(self.engine.get_tensor_shape(name))
            if min(shape) < 0:
                raise ValueError(f'Output {name} has a variable size {shape}, which is not supported')
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            self.buffers[name], address = self.cuda.shared(shape, dtype)
            self.context.set_tensor_address(name, address)
            (self.inputs if is_input else self.outputs).append(name)

    def max_shape(self, name):
        if min(self.engine.get_tensor_shape(name)) >= 0:
            return tuple(self.engine.get_tensor_shape(name))
        return tuple(self.engine.get_tensor_profile_shape(name, 0)[2])

    def take(self, name, other, output):
        """Read the input `name` directly from an output of another engine, without a copy."""
        if other.buffers[output].shape != self.buffers[name].shape or \
                other.buffers[output].dtype != self.buffers[name].dtype:
            raise ValueError(f'{output} does not fit {name}')
        self.source = other                                # keeps its memory alive
        self.context.set_tensor_address(name, other.buffers[output].ctypes.data)
        self.inputs.remove(name)

    def run(self, **inputs):
        if set(inputs) != set(self.inputs):
            raise ValueError(f'The engine expects the inputs {self.inputs}')
        for name, a in inputs.items():
            self.buffers[name].reshape(-1)[:a.size] = a.reshape(-1)
            if not self.context.set_input_shape(name, a.shape):
                raise ValueError(f'{name} {a.shape} is outside the range the engine was built for')
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError('TensorRT failed; see its message above')
        self.cuda('StreamSynchronize', self.stream)
        return [self.buffers[n] for n in self.outputs]


def build(onnx, output, dynamic=None, half=True, typed=False):
    """dynamic: smallest, usual and largest value of every variable dimension. typed: every layer
    gets the precision it has in the ONNX file, instead of 16 bit wherever that is fast."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = [trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED] if typed else []
    network = builder.create_network(sum(1 << int(f) for f in flags))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        raise ValueError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    if half and not typed:
        config.set_flag(trt.BuilderFlag.FP16)
    shapes = {network.get_input(i).name: tuple(network.get_input(i).shape)
              for i in range(network.num_inputs)}
    if any(-1 in s for s in shapes.values()):
        if not dynamic:
            raise ValueError(f'Inputs {shapes} have a variable size: give --dynamic')
        profile = builder.create_optimization_profile()
        for name, shape in shapes.items():
            profile.set_shape(name, *[[v if d < 0 else d for d in shape] for v in dynamic])
        config.add_optimization_profile(profile)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError('TensorRT could not build the engine; see its messages above')
    with open(output, 'wb') as f:
        f.write(engine)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('onnx')
    ap.add_argument('output')
    ap.add_argument('--dynamic', type=int, nargs=3, metavar=('MIN', 'USUAL', 'MAX'))
    ap.add_argument('--full-precision', action='store_true', help='32-bit instead of 16-bit')
    ap.add_argument('--typed', action='store_true', help='keep the precisions of the ONNX file')
    args = ap.parse_args()
    build(args.onnx, args.output, args.dynamic, not args.full_precision, args.typed)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
