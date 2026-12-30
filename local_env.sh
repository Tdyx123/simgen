# Source from bash on the collection host.
simgen_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/miniforge3/envs/robocasa/bin:$PATH"
export PYTHONPATH="$simgen_root:$simgen_root/.deps${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2
unset simgen_root
