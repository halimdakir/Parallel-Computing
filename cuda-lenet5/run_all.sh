#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$root/results"
report=$(mktemp -d "$root/results/lenet-XXXXXX")
printf 'Benchmark report: %s\n' "$report"

{
    date -u
    uname -sm
    if command -v lscpu >/dev/null; then
        lscpu
    fi
    nvidia-smi --query-gpu=name,driver_version --format=csv
    nvcc --version
} > "$report/environment.log"
make -B -C "$root" all > "$report/build.log" 2>&1 || {
    cat "$report/build.log" >&2
    exit 1
}

"$root/build/lenet_gpu" --verify 2>&1 | tee "$report/verification.log"

for backend in cpu gpu; do
    "$root/build/lenet_$backend" "$@" 2>&1 | tee "$report/$backend.log"
done

"${PYTHON:-python3}" - "$report" <<'PY'
from pathlib import Path
import math
import sys

report = Path(sys.argv[1])
cpu = (report / "cpu.log").read_text()
gpu = (report / "gpu.log").read_text()

def duration(log, phase):
    prefix = f"{phase} wall seconds: "
    values = [float(line[len(prefix):]) for line in log.splitlines() if line.startswith(prefix)]
    if len(values) != 1 or not math.isfinite(values[0]) or values[0] <= 0:
        raise SystemExit(f"Missing or invalid timing for {phase}")
    return values[0]

with (report / "summary.txt").open("x") as output:
    for phase in ("Training", "Classification"):
        print(f"{phase} wall speedup vs CPU: {duration(cpu, phase) / duration(gpu, phase):.3f}x", file=output)
PY
