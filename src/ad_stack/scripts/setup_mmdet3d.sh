#!/bin/bash
# Build an environment for BEVFusion on a recent NVIDIA GPU, such as the RTX 5080, without root.
#   bash scripts/setup_mmdet3d.sh ~/bevfusion
# MMDetection3D has no ready-made packages for these GPUs, so its operators are compiled here for
# the GPU of this machine. Needs git, g++, conda and a CUDA toolkit of the same version as PyTorch:
# CUDA_HOME, default /usr/local/cuda-13.0. Takes about 15 minutes and 8 GB.
# For another toolkit set CUDA_HOME, TORCH_INDEX (e.g. .../whl/cu126) and, for example, ARCH=8.6.
set -euo pipefail
DIR=$(realpath -m "${1:?give the folder to create}")
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}
ARCH=${ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)}
CONDA=${CONDA_EXE:-$(command -v conda || echo ~/miniconda3/bin/conda)}
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "no nvcc in $CUDA_HOME/bin; set CUDA_HOME"; exit 1; }
# gcc and g++ can be different versions; compile everything with the one that has C++ support.
gxx=$(g++ -dumpversion | cut -d. -f1)
if [ -z "${CC:-}" ] && [ "$(gcc -dumpversion | cut -d. -f1)" != "$gxx" ]; then
    export CC=gcc-$gxx CXX=g++-$gxx
    export NVCC_CCBIN=$(command -v "$CXX")
fi
[ ! -e "$DIR" ] || { echo "$DIR already exists"; exit 1; }
mkdir -p "$DIR/src"; cd "$DIR"

"$CONDA" create -y -q -p "$DIR/env" --override-channels -c conda-forge python=3.10 cmake ninja
PY=$DIR/env/bin/python
export PATH=$CUDA_HOME/bin:$DIR/env/bin:$PATH
$PY -m pip install -q setuptools==67.6.0 wheel torch==2.9.0 torchvision==0.24.0 \
    --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple
$PY -m pip install -q numpy==1.26.4 mmengine==0.10.7 pccm ccimport pybind11 fire psutil \
    scipy==1.15.3 numba==0.62.1 pandas Shapely==1.8.5.post1 opencv-python==4.11.0.86 pillow \
    pyyaml addict yapf nuscenes-devkit==1.1.11 'matplotlib<3.9' pycocotools terminaltables \
    plyfile trimesh lyft_dataset_sdk networkx tensorboard
$PY -m pip install -q --no-deps mmdet==3.2.0

clone() { git clone -q --depth 1 -c advice.detachedHead=false "${@:2}" "src/$1"; }
clone mmcv -b v2.1.0 https://github.com/open-mmlab/mmcv.git
clone cumm https://github.com/FindDefinition/cumm.git
clone spconv https://github.com/traveller59/spconv.git
git clone -q --depth 1 -c advice.detachedHead=false -b v1.4.0 \
    https://github.com/open-mmlab/mmdetection3d.git mmdetection3d

# cumm does not know the GPU of the Jetson Thor (11.0) yet.
grep -q '"11.0"' src/cumm/cumm/common.py || sed -i 's/"10.0", "12.0"/"10.0", "11.0", "12.0"/' src/cumm/cumm/common.py

echo "Compiling for GPU architecture $ARCH; logs are in $DIR/*.log"
export TORCH_CUDA_ARCH_LIST=$ARCH CUMM_CUDA_ARCH_LIST=$ARCH FORCE_CUDA=1 MMCV_WITH_OPS=1
export CUMM_DISABLE_JIT=1 SPCONV_DISABLE_JIT=1 MAX_JOBS=$(( ($(nproc) + 1) / 2 ))
PIP="$PY -m pip install --no-build-isolation --no-deps -v"
$PIP ./src/mmcv > mmcv.log 2>&1 & a=$!
{ $PIP ./src/cumm && $PIP ./src/spconv; } > spconv.log 2>&1 & b=$!
wait $a || { echo "mmcv failed, see mmcv.log"; exit 1; }
wait $b || { echo "spconv failed, see spconv.log"; exit 1; }
cd mmdetection3d
sm=${ARCH/./}
sed -i "/gencode=arch/d; s/'-D__CUDA_NO_HALF2_OPERATORS__',/&\n            '-gencode=arch=compute_$sm,code=sm_$sm',/" \
    projects/BEVFusion/setup.py
$PY projects/BEVFusion/setup.py build_ext --inplace > ../bevfusion.log 2>&1 ||
    { echo "BEVFusion failed, see bevfusion.log"; exit 1; }

mkdir -p modelzoo_mmdetection3d
$PY - <<'EOF'
import os, urllib.request
base = 'https://download.openmmlab.com/mmdetection3d/v1.1.0_models/bevfusion/'
for name in ('bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-2628f933.pth',
             'bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d-5239b1af.pth'):
    path = 'modelzoo_mmdetection3d/' + name
    urllib.request.urlretrieve(base + name, path + '.part')
    os.replace(path + '.part', path)
EOF
echo "Done. Now set:"
echo "  export AD_MMDET3D_PYTHON=$PY AD_MMDET3D_ROOT=$DIR/mmdetection3d"
