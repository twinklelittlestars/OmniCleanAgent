#!/usr/bin/env bash
# Install the Python workers in separate virtual environments.
set -eu
cd "$(dirname "$0")/../../.."
for name in raha holoclean bclean; do
  case "$name" in
    raha) py="${PYTHON312:-python3.12}" ;;
    *) py="${PYTHON39:-python3.9}" ;;
  esac
  dir=".envs/$name"
  "$py" -m venv "$dir"
  exe="$dir/bin/python"
  "$exe" -m pip install --upgrade pip wheel
  opts=(--no-deps)
  if [[ "$name" == bclean ]]; then
    "$exe" -m pip install numpy==1.26.4 scipy==1.10.1 'cython<3' 'setuptools<70'
    opts+=(--no-build-isolation)
  fi
  "$exe" -m pip install "${opts[@]}" -r "code/src/generators/$name.txt"
  "$exe" -m pip check
done
