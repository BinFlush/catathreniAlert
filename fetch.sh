#!/bin/bash
set -euo pipefail

remote="ubuntu@192.168.0.12"
src="~/catathrenia/captures/"
dst="./captures/"


rsync -av --remove-source-files -e ssh "$remote:$src" "$dst"
