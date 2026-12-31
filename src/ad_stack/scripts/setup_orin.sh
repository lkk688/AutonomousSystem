#!/bin/bash
# Python with PyTorch and TensorRT for a Jetson Orin with JetPack 6.2, without root.
#   bash scripts/setup_orin.sh ~/ad_env        # about 1.7 GB
#   source ~/ad_env/activate.sh                # in every terminal, after activating ROS 2
# ONNX Runtime is left out: its build for JetPack 6 needs NumPy 1. Use TensorRT engines instead.
# JetPack must include CUDA and TensorRT (package nvidia-jetpack) and python3-venv.
set -euo pipefail
DIR=$(realpath -m "${1:?give the folder to create}")
[ ! -e "$DIR" ] || { echo "$DIR already exists"; exit 1; }
TRT=/usr/lib/python3.10/dist-packages/tensorrt
[ -d "$TRT" ] || { echo "TensorRT for Python 3.10 not found; install nvidia-jetpack"; exit 1; }
/usr/bin/python3 -m venv "$DIR"
pip() { "$DIR/bin/python" -m pip install -q "$@"; }
pip -U pip
# PyTorch from pypi.org does not run on this GPU; NVIDIA's Jetson index has the right builds.
pip --index-url https://pypi.jetson-ai-lab.io/jp6/cu126 --extra-index-url https://pypi.org/simple \
    torch==2.9.1 torchvision==0.24.1
pip "numpy<2.3" scipy pyyaml pillow pytest shapely pyquaternion pybind11 opencv-python-headless \
    scikit-learn cachetools matplotlib rfdetr
pip --no-deps nuscenes-devkit "nvidia-cudss-cu12<1"        # cudss: a library this PyTorch needs
ln -s "$TRT" "$DIR/lib/python3.10/site-packages/tensorrt"
cat > "$DIR/activate.sh" <<EOF
export AD_TORCH_PYTHON=$DIR/bin/python
export LD_LIBRARY_PATH=\${LD_LIBRARY_PATH:+\$LD_LIBRARY_PATH:}/usr/local/cuda/lib64:$DIR/lib/python3.10/site-packages/nvidia/cu12/lib
EOF
source "$DIR/activate.sh"
"$AD_TORCH_PYTHON" -c "import tensorrt, torch; assert torch.cuda.is_available(); print('PyTorch', torch.__version__, '- TensorRT', tensorrt.__version__, '-', torch.cuda.get_device_name(0))"
echo "Done. Now run: source $DIR/activate.sh"
