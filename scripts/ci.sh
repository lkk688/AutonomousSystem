#!/bin/bash
# What the continuous integration runs, here or on GitHub (.github/workflows/ci.yaml).
#
#   docker run --rm -v $PWD:/repo:ro ros:jazzy  bash /repo/scripts/ci.sh ros       # build and test, without PyTorch
#   docker run --rm -v $PWD:/repo:ro ros:lyrical bash /repo/scripts/ci.sh ros
#   docker run --rm -v $PWD:/repo:ro ros:jazzy  bash /repo/scripts/ci.sh networks  # tests that need PyTorch (CPU)
#   docker run --rm -v $PWD:/repo:ro ros:jazzy  bash /repo/scripts/ci.sh lint
#
# The repository is only read; everything is built in $CI_WS.
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
ws=${CI_WS:-/tmp/ci_ws}
# The packages that need no camera driver, Isaac ROS or other submodule.
packages=(ad_msgs ad_stack my_interfaces mycpackage cpp_parameters mypypackage)

step() { echo; echo "=== $*"; }

pip_install() { python3 -m pip install --quiet --no-cache-dir --break-system-packages --root-user-action=ignore "$@"; }

build() {
    step "Install what package.xml asks for"
    export DEBIAN_FRONTEND=noninteractive
    if [ -e /.dockerenv ] || [ -n "$GITHUB_ACTIONS" ]; then        # a container that is thrown away: be quick
        echo 'APT::Install-Recommends "false";' > /etc/apt/apt.conf.d/99ci
        echo force-unsafe-io > /etc/dpkg/dpkg.cfg.d/99ci
    fi
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends python3-pip python3-pytest python3-pytest-timeout \
        python3-pytest-xdist > /tmp/apt.log || { tail -20 /tmp/apt.log; exit 1; }
    mkdir -p "$ws/src"
    for p in "${packages[@]}"; do cp -r "$repo/src/$p" "$ws/src/"; done
    cd "$ws"
    [ -e /etc/ros/rosdep/sources.list.d/20-default.list ] || rosdep init
    rosdep update --rosdistro "$ROS_DISTRO" > /tmp/rosdep.log 2>&1 || { cat /tmp/rosdep.log; exit 1; }
    # RViz is large and only for people.
    rosdep install --from-paths src --ignore-src -y --rosdistro "$ROS_DISTRO" --skip-keys rviz2 \
        -t buildtool -t build -t build_export -t exec > /tmp/rosdep.log 2>&1 || { tail -30 /tmp/rosdep.log; exit 1; }
    step "Build for $ROS_DISTRO"
    source "/opt/ros/$ROS_DISTRO/setup.bash"
    colcon build --event-handlers console_direct- --cmake-args -DBUILD_TESTING=OFF
    source install/setup.bash
    export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
}

# One process per file: the tests of a file may share a ROS domain. launch_testing's plugins are not used, and
# break with some versions of pytest.
tests() {
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pytest -p no:cacheprovider -p no:launch_testing \
        -p no:launch_ros -W ignore --timeout 300 -rs --durations 8 "$@"
}

case "$1" in
ros)
    build
    step "The examples talk to each other"
    for run in "mypypackage mypypackage_launch.py|I heard" "cpp_parameters cpp_parameters_launch.py|Hello earth"; do
        timeout -s INT 8 ros2 launch ${run%|*} > /tmp/example.log 2>&1 || true
        grep -m 1 "${run#*|}" /tmp/example.log || { cat /tmp/example.log; exit 1; }
    done
    { timeout -s INT 7 ros2 run mycpackage listener & timeout -s INT 6 ros2 run mycpackage mycnode; wait; } \
        > /tmp/example.log 2>&1 || true
    grep -m 1 "I heard" /tmp/example.log || { cat /tmp/example.log; exit 1; }
    step "Tests"
    cd src/ad_stack
    tests -n "${CI_JOBS:-$(nproc)}" --dist loadfile test --ignore test/test_launch.py \
        --ignore test/test_stack_nodes.py
    step "Nodes in real time, so nothing else runs beside them"
    tests test/test_stack_nodes.py test/test_launch.py
    ;;
networks)
    build
    step "PyTorch for the CPU"
    pip_install --ignore-installed "numpy<2" torch torchvision --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple
    pip_install "numpy<2" onnx onnxruntime shapely pyquaternion
    step "Tests that need it"
    cd src/ad_stack
    # shellcheck disable=SC2046
    tests -n "${CI_JOBS:-$(nproc)}" --dist loadfile $(grep -l "importorskip('torch')\|import torch" test/test_*.py)
    ;;
lint)
    command -v pip3 > /dev/null || { apt-get update -qq; apt-get install -y -qq python3-pip > /dev/null; }
    pip_install "ruff==${RUFF_VERSION:-0.17.8}"
    cd "$repo"
    step "Our packages: errors, unused names and style"
    python3 -m ruff check --no-cache --select E,F,W --line-length 120 src/ad_stack
    step "Older packages: only what cannot run"
    python3 -m ruff check --no-cache --select E9 src/mypypackage src/cpp_parameters src/yolopyinference
    ;;
*)
    sed -n '2,10p' "$0"
    exit 2
    ;;
esac
