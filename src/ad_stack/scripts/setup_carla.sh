#!/bin/bash
# CARLA 1.0 for ad_stack, without root. Ubuntu 22.04 or 24.04, NVIDIA driver 570 or newer, 16 GB of GPU memory.
#
#   bash scripts/setup_carla.sh ~/carla          # 13 GB to download, 22 GB on the disk with --maps
#   bash scripts/setup_carla.sh ~/carla --maps   # and the towns 01 to 07, 11, 13, Town_C, ...: 6.4 GB more
#   source ~/carla/activate.sh && carla_server   # starts the simulator without a window
set -eo pipefail
[ -n "$1" ] || { sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 1; }
mkdir -p "$1"; root=$(cd "$1" && pwd); url=https://downloads.carlasim.com/Linux; python=${PYTHON:-python3}
version=$($python -c 'import sys; print("cp%d%d" % sys.version_info[:2])')

get() {                                                 # wget -c goes on where it stopped
    wget -c -t 20 -T 30 -P "$root" "$url/$1"
    [ "$(stat -c %s "$root/$1")" = "$2" ] || { echo "$1 is not complete: run this again"; exit 1; }
}
if [ ! -e "$root/Carla-1.0-Linux-Shipping/CarlaUnreal.sh" ]; then
    get CARLA_1.0.tar.gz 14097432298
    tar xf "$root/CARLA_1.0.tar.gz" -C "$root" && rm "$root/CARLA_1.0.tar.gz"
fi
sim=$root/Carla-1.0-Linux-Shipping
if [ "$2" = --maps ] && [ ! -d "$sim/CarlaUnreal/Packs/AdditionalMaps" ]; then
    get AdditionalMaps_1.0.tar.gz 6830970279
    (cd "$sim" && $python Tools/carla_pack.py install "$root/AdditionalMaps_1.0.tar.gz" --server .)
    rm "$root/AdditionalMaps_1.0.tar.gz"
fi
wheel=$(ls "$sim"/PythonAPI/carla/dist/carla-1.0-"$version"-*.whl) || { echo "No CARLA client for $version"; exit 1; }
rm -rf "$root/client" && mkdir "$root/client" && $python -m zipfile -e "$wheel" "$root/client"
cat > "$root/activate.sh" <<END
export CARLA_ROOT=$sim PYTHONPATH=$root/client\${PYTHONPATH:+:\$PYTHONPATH}
# Low quality needs 7 GB of GPU memory with six cameras. The full one does not fit into 16 GB.
carla_server() { bash "\$CARLA_ROOT/CarlaUnreal.sh" -RenderOffScreen -nosound -quality-level=\${CARLA_QUALITY:-Low} "\$@"; }
END
PYTHONPATH=$root/client $python -c 'import carla; print("CARLA client is ready")'
echo "source $root/activate.sh"
