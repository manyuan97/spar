#!/bin/bash
# /isaac-sim/python.sh with `exec`: the same variables, but Python replaces this shell. A server signals and
# reaps its Apps directly; python.sh would keep bash in between and turn every nonzero exit into 1.
set -e
# A pip-installed Isaac Sim environment initializes its libraries through AppLauncher.
# Keep the container's setup as the default; callers may select an existing simulator environment.
if [ -n "${ROBODOJO_ISAAC_PYTHON:-}" ]; then
  exec "$ROBODOJO_ISAAC_PYTHON" "$@"
fi
ISAAC=${ISAAC_SIM_ROOT:-/isaac-sim}
export CARB_APP_PATH=$ISAAC/kit ISAAC_PATH=$ISAAC EXP_PATH=$ISAAC/apps
# shellcheck source=/dev/null
source "$ISAAC/setup_python_env.sh"
# python.sh's preload of Kit's libcarb, ahead of the caller's (spar/rl_engine/envs/robodojo/apps.py preloads the Apps' inotify)
export RESOURCE_NAME=IsaacSim LD_PRELOAD="$ISAAC/kit/libcarb.so${LD_PRELOAD:+ $LD_PRELOAD}"
exec "${PYTHONEXE:-$ISAAC/kit/python/bin/python3}" "$@"
