#!/usr/bin/env bash
#
# Build the conda environment for VALP on the ant mazes (`valp` by default):
#
#     scripts/setup_env.sh                 # create or update `valp`
#     scripts/setup_env.sh my-env-name     # another name
#
# Safe to re-run. Besides `requirements.txt`, it fetches the MuJoCo 2.0 binaries, writes
# an activation hook with the paths mujoco-py needs, and builds mujoco-py 2.0.2.13 with
# GPU (EGL) rendering.
#
# Afterwards:
#
#     conda activate valp
#     python scripts/train.py
#
set -euo pipefail

ENV_NAME="${1:-valp}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10.8}"
MUJOCO_DIR="${MUJOCO_DIR:-$HOME/.mujoco}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA="${CONDA_EXE:-$(command -v conda || true)}"
if [ -z "$CONDA" ]; then
    echo "conda not found: set \$CONDA_EXE or put conda on PATH" >&2
    exit 1
fi

step() { printf '\n=== %s\n' "$*"; }

# ---------------------------------------------------------------------------
step "1/6  MuJoCo 2.0 binaries in $MUJOCO_DIR"
# ---------------------------------------------------------------------------
# mujoco-py 2.0.2.13 looks for `mujoco200`.
mkdir -p "$MUJOCO_DIR"
if [ -d "$MUJOCO_DIR/mujoco200" ]; then
    echo "already present, skipping download"
else
    ( cd "$MUJOCO_DIR"
      curl -sSLO https://www.roboti.us/download/mujoco200_linux.zip
      unzip -q -o mujoco200_linux.zip
      mv mujoco200_linux mujoco200
      rm -f mujoco200_linux.zip )
fi
[ -f "$MUJOCO_DIR/mjkey.txt" ] \
    || curl -sSL -o "$MUJOCO_DIR/mjkey.txt" https://www.roboti.us/file/mjkey.txt
test -f "$MUJOCO_DIR/mujoco200/bin/libmujoco200.so"
test -f "$MUJOCO_DIR/mujoco200/bin/libglewegl.so"

# ---------------------------------------------------------------------------
step "2/6  conda env $ENV_NAME (python $PYTHON_VERSION)"
# ---------------------------------------------------------------------------
# mujoco-py's build needs `patchelf` and `glew`.
if "$CONDA" env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "already exists, installing into it"
    "$CONDA" install -y -n "$ENV_NAME" -c conda-forge patchelf glew >/dev/null
else
    "$CONDA" create -y -n "$ENV_NAME" -c conda-forge \
        "python=$PYTHON_VERSION" patchelf glew >/dev/null
fi
ENV_PREFIX="$("$CONDA" run --no-capture-output -n "$ENV_NAME" \
    python -c 'import sys; print(sys.prefix)' | tail -1)"
PY="$ENV_PREFIX/bin/python"
# So the build finds the env's `patchelf`.
export PATH="$ENV_PREFIX/bin:$PATH"
echo "prefix: $ENV_PREFIX"

# ---------------------------------------------------------------------------
step "3/6  activation hook"
# ---------------------------------------------------------------------------
# Exported here as well for the build steps below.
mkdir -p "$ENV_PREFIX/etc/conda/activate.d" "$ENV_PREFIX/etc/conda/deactivate.d"
cat > "$ENV_PREFIX/etc/conda/activate.d/mujoco.sh" <<'HOOK'
#!/bin/sh
# MuJoCo 2.0 paths for mujoco-py 2.0.2.13.
export _VALP_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco200"
export MUJOCO_PY_MJKEY_PATH="$HOME/.mujoco/mjkey.txt"
export LD_LIBRARY_PATH="$HOME/.mujoco/mujoco200/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
# Leave GPU memory for MuJoCo's render contexts.
export XLA_PYTHON_CLIENT_PREALLOCATE="false"
HOOK
cat > "$ENV_PREFIX/etc/conda/deactivate.d/mujoco.sh" <<'HOOK'
#!/bin/sh
export LD_LIBRARY_PATH="${_VALP_OLD_LD_LIBRARY_PATH:-}"
unset _VALP_OLD_LD_LIBRARY_PATH MUJOCO_PY_MUJOCO_PATH MUJOCO_PY_MJKEY_PATH
HOOK
chmod +x "$ENV_PREFIX/etc/conda/activate.d/mujoco.sh" \
         "$ENV_PREFIX/etc/conda/deactivate.d/mujoco.sh"
export MUJOCO_PY_MUJOCO_PATH="$MUJOCO_DIR/mujoco200"
export MUJOCO_PY_MJKEY_PATH="$MUJOCO_DIR/mjkey.txt"
export LD_LIBRARY_PATH="$MUJOCO_DIR/mujoco200/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
echo "written"

# ---------------------------------------------------------------------------
step "4/6  mujoco-py 2.0.2.13, built against the EGL renderer"
# ---------------------------------------------------------------------------
# Patches the source to detect the NVIDIA driver under /usr/lib/nvidia (as mujoco-py
# 2.1.2.14 does), so that the GPU extension is built.
if "$PY" -c "import mujoco_py" >/dev/null 2>&1; then
    echo "already importable, skipping"
else
    "$PY" -m pip install -q "numpy==1.26.4" "Cython==0.29.37" "setuptools==65.5.1" \
        "wheel==0.38.4" "fasteners==0.20" "glfw==2.10.2" "cffi==1.17.1" \
        "imageio==2.35.1"
    BUILD_DIR="$(mktemp -d)"
    trap 'rm -rf "$BUILD_DIR"' EXIT
    "$PY" -m pip download -q --no-deps --no-binary :all: --no-build-isolation \
        "mujoco-py==2.0.2.13" -d "$BUILD_DIR"
    tar xzf "$BUILD_DIR/mujoco-py-2.0.2.13.tar.gz" -C "$BUILD_DIR"
    "$PY" - "$BUILD_DIR/mujoco-py-2.0.2.13/mujoco_py/builder.py" <<'PATCH'
import sys
path = sys.argv[1]
src = open(path).read()
old = """        return docker_path
    paths = glob.glob('/usr/lib/nvidia-[0-9][0-9][0-9]')"""
new = """        return docker_path
    # As in mujoco-py 2.1.2.14.
    nvidia_path = '/usr/lib/nvidia'
    if exists(nvidia_path):
        return nvidia_path
    paths = glob.glob('/usr/lib/nvidia-[0-9][0-9][0-9]')"""
if "nvidia_path = '/usr/lib/nvidia'" in src:
    print("  builder.py already patched")
elif old in src:
    open(path, "w").write(src.replace(old, new, 1))
    print("  patched builder.py for /usr/lib/nvidia")
else:
    sys.exit("builder.py is not mujoco-py 2.0.2.13's; refusing to patch")
PATCH
    "$PY" -m pip install -q --no-build-isolation \
        "$BUILD_DIR/mujoco-py-2.0.2.13"
fi
"$PY" -c "
import mujoco_py
so = mujoco_py.builder.cymj.__file__
assert 'gpu' in so, f'mujoco-py built its software renderer: {so}'
print('  mujoco_py', mujoco_py.__version__, '->', so.rsplit('/', 1)[-1])"

# ---------------------------------------------------------------------------
step "5/6  requirements.txt"
# ---------------------------------------------------------------------------
"$PY" -m pip install -q -r "$REPO_DIR/requirements.txt"
"$PY" -m pip install -q -e "$REPO_DIR"

# ---------------------------------------------------------------------------
step "6/6  check"
# ---------------------------------------------------------------------------
"$PY" - <<'CHECK'
import numpy, gym, mujoco_py, gymnasium, jax
print(f"  numpy      {numpy.__version__}")
print(f"  gym        {gym.__version__}   + mujoco_py {mujoco_py.__version__}")
print(f"  gymnasium  {gymnasium.__version__}   + jax {jax.__version__}")
import hrl
from hrl.envs.maze import MAZE_ENVS, describe, make_maze_vec
import types
cfg = types.SimpleNamespace(image_input=False)
env = make_maze_vec(cfg, "AntMaze1-v1", num_envs=1, seed=0, render_mode="rgb_array")
obs, _ = env.reset()
frame = env.render()
frame = frame[0] if isinstance(frame, (tuple, list)) else frame
print()
print(describe(cfg, "AntMaze1-v1", env))
print(f"  render            {frame.shape} {frame.dtype}")
print(f"  ids registered    {len(MAZE_ENVS)}")
env.close()
CHECK

cat <<EOF

Done. Run with:

    conda activate $ENV_NAME
    python scripts/train.py algo=valp
EOF
