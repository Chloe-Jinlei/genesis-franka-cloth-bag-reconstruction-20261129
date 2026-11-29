#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYOPENGL_PLATFORM=egl
exec .venv/bin/python controller.py "$@"
