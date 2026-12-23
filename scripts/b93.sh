#!/usr/bin/env bash
# Run from Linux or WSL. Only completed checkpoint writes advance the resume pointer.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2

python=${B93_PYTHON:-}
if [[ -z "$python" ]]; then
  if [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
  elif [[ -x "$HOME/xuandun-sm/venv/bin/python" ]]; then
    python="$HOME/xuandun-sm/venv/bin/python"
  else
    python=python3
  fi
fi
mode=${1:-}
shift || :
case "$mode" in
  start|resume) ;;
  *) echo "Usage: bash scripts/b93.sh {start|resume} [--iterations N] [--envs N] [--hours N] [--gui] [--recovery] [--flips]" >&2; exit 2 ;;
esac

mkdir -p logs
exec 9>logs/training.lock
flock -n 9 || { echo "A training session is already running." >&2; exit 3; }
if [[ "$mode" == resume ]]; then
  source_dir=checkpoints/latest
  if [[ -f logs/B93-checkpoint.txt ]]; then
    prev=$(<logs/B93-checkpoint.txt)
    [[ "$prev" =~ ^b93-[0-9-]+$ ]] || exit 4
    source_dir="logs/$prev"
  fi
  if [[ ! -s "$source_dir/latest.pt" || ! -s "$source_dir/config.json" ]]; then
    echo "Incomplete checkpoint in $source_dir" >&2
    exit 4
  fi
  set -- --resume "$source_dir/latest.pt" "$@"
fi

run="b93-$(date +%Y%m%d-%H%M%S)-$$"
mkdir "logs/$run"
printf '%s\n' "$run" > logs/B93-current.tmp
mv logs/B93-current.tmp logs/B93-current.txt
echo "logs/$run"
exec >> "logs/$run/train.log" 2>&1
trap 'echo $? > "logs/$run/exit-code.txt"' EXIT
"$python" -u -m supermimic.scripts.train_b93 --directory "logs/$run" "$@"
