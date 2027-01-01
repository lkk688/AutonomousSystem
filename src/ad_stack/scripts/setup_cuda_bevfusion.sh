#!/bin/bash
# Compile CUDA-BEVFusion from NVIDIA's Lidar_AI_Solution and build its TensorRT engines.
#   bash setup_cuda_bevfusion.sh <folder> [variant ...]      variants: resnet50int8 resnet50 swint
# Tested in docker/Dockerfile.thor on a Jetson Thor (JetPack 7.1), and on a Jetson Orin Nano (JetPack
# 6.2) without Docker. For another machine set the variables below; TensorRT needs its headers and
# trtexec. Needs protobuf-compiler and libprotobuf-dev. Without root, unpack those packages with
# apt-get download and dpkg -x (also libprotobuf23 and libprotoc23) into a folder and set PROTOBUF_PREFIX=<folder>/usr.
# NVIDIA's sparse convolution library exists for CUDA 11.4, 12.8 and 13.0, from sm_80 on.
# The models come from the download link in NVIDIA's README; set MODEL_ZIP to use a local copy.
set -euo pipefail
DIR=$(realpath -m "${1:?folder}"); shift
VARIANTS=${*:-resnet50int8}
: "${CUDA_HOME:=/usr/local/cuda}" "${PYTHON:=python3}" "${PROTOBUF_PREFIX:=/usr}"
case $("$CUDA_HOME/bin/nvcc" --version) in
  *"release 11."*) : "${SPCONV_CUDA_VERSION:=11.4}" ;;
  *"release 12."*) : "${SPCONV_CUDA_VERSION:=12.8}" ;;
  *) : "${SPCONV_CUDA_VERSION:=13.0}" ;;
esac
ARCH=$(uname -m)
: "${TensorRT_Lib:=/usr/lib/$ARCH-linux-gnu}" "${TensorRT_Inc:=/usr/include/$ARCH-linux-gnu}"
: "${TRTEXEC:=$(command -v trtexec || ls /opt/tensorrt/bin/trtexec /usr/src/tensorrt/bin/trtexec 2> /dev/null | head -1)}"
export CUDA_HOME SPCONV_CUDA_VERSION TensorRT_Lib TensorRT_Inc USE_Python=ON
export CUDA_Lib=$CUDA_HOME/lib64 CUDA_Inc=$CUDA_HOME/include PATH=$CUDA_HOME/bin:$PATH
export Python_Inc=$($PYTHON -c "import sysconfig; print(sysconfig.get_path('include'))")
export Python_Lib=$($PYTHON -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")
export Python_Soname=$($PYTHON -c "import sysconfig; print(sysconfig.get_config_var('LDLIBRARY').replace('.a', '.so'))")
$PYTHON -c "import pybind11" || { echo "Install pybind11 for $PYTHON"; exit 1; }

if [ ! -d "$DIR/CUDA-BEVFusion" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution.git "$DIR"
  git -C "$DIR" submodule update --init --depth 1 dependencies/dlpack dependencies/stb
fi
SPCONV=libraries/3DSparseConvolution/libspconv/lib/${ARCH}_cuda$SPCONV_CUDA_VERSION/libspconv.so
if [ "$(stat -c %s "$DIR/$SPCONV")" -lt 1000000 ]; then    # still a Git LFS pointer
  curl -fL -o "$DIR/$SPCONV" "https://media.githubusercontent.com/media/NVIDIA-AI-IOT/Lidar_AI_Solution/main/$SPCONV"
fi
cd "$DIR/CUDA-BEVFusion"
if [ ! -d model ]; then
  ZIP=${MODEL_ZIP:-model.zip}
  [ -f "$ZIP" ] || curl -fL -o "$ZIP" https://nvidia.box.com/shared/static/vc1ezra9kw7gu7wg3v8cwuiqshwr8b39
  $PYTHON -m zipfile -e "$ZIP" .
fi

# Two changes to their build. Code for exactly this GPU, because an older driver rejects the
# intermediate code of a newer CUDA; and a current pybind11, because theirs breaks with NumPy 2.
export CUDASM=${CUDASM:-$(bash -c '. tool/cudasm.sh; echo $cudasm')}
sed -i 's/code=compute_/code=sm_/' CMakeLists.txt
sed -i "s#\.\./dependencies/pybind11/include#$($PYTHON -c 'import pybind11; print(pybind11.get_include())')#" CMakeLists.txt
sed -i "s#^protoc=.*#protoc=$PROTOBUF_PREFIX/bin/protoc#" src/onnx/make_pb.sh
export LD_LIBRARY_PATH=$PROTOBUF_PREFIX/lib/$ARCH-linux-gnu:${LD_LIBRARY_PATH:-}
bash src/onnx/make_pb.sh > /dev/null
cmake -B build -S . -DCMAKE_PREFIX_PATH="$PROTOBUF_PREFIX" > /dev/null && make -C build -j"$(nproc)" pybev 2>&1 | grep -E "error|cannot find|undefined|Built target" || true
cp "../$SPCONV" build/ && ls build/libpybev.so

engine() {                                                 # variant, network, precision, inputs, outputs
  local out=model/$1/build in o
  [ -s "$out/$2.plan" ] && return
  mkdir -p "$out"
  in=$(printf 'fp16:chw,%.0s' $(seq "$4")); o=$(printf 'fp16:chw,%.0s' $(seq "$5"))
  echo "Building $1/$2"
  # shellcheck disable=SC2086
  "$TRTEXEC" --onnx="model/$1/$2.onnx" $3 --inputIOFormats="${in%,}" --outputIOFormats="${o%,}" \
    --saveEngine="$out/$2.plan" --memPoolSize=workspace:2048 --skipInference > "$out/$2.log" 2>&1 \
    || { grep -a "\[E\]" "$out/$2.log" | head -5; rm -f "$out/$2.plan"; exit 1; }
}
for v in $VARIANTS; do
  p=--fp16; [[ $v == *int8 ]] && p="--fp16 --int8"
  engine "$v" camera.backbone "$p" 2 2
  engine "$v" fuser "$p" 2 1
  engine "$v" camera.vtransform --fp16 1 1
  engine "$v" head.bbox --fp16 1 6
done
echo "Done. export AD_CUDA_BEVFUSION=$DIR/CUDA-BEVFusion"
