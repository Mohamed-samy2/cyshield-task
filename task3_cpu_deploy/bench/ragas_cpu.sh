#!/usr/bin/env bash
# RAGAS on the running CPU stack. Usage (from task3_cpu_deploy/): N=20 bench/ragas_cpu.sh
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
docker run --rm --network story-task3_default -e N="${N:-20}" -e PIP_ROOT_USER_ACTION=ignore \
  -v "$root:/work:ro" -v "$root/task3_cpu_deploy/bench/results:/out" python:3.12-slim \
  bash -euc 'pip install -q --no-cache-dir "ragas==0.4.4" langchain-openai httpx pandas && python -u /work/task3_cpu_deploy/bench/ragas_cpu.py'
