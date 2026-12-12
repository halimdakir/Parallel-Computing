import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
SORTS = ("oddevensort_seq", "oddevensort_task1", "oddevensort_task2")
REDUCERS = ("gauss_sequential", "gauss_parallel")


def invoke(build, program, *options, failure=None, timeout=None):
    executable = build / (program + (".exe" if os.name == "nt" else ""))
    command = [str(executable), *map(str, options)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if failure:
        if result.returncode == 0 or failure not in result.stderr:
            raise ValueError(f"{program} did not report {failure!r}: {result.stderr.strip()}")
    elif result.returncode:
        raise ValueError(f"{program} exited with status {result.returncode}: {result.stderr.strip()}")
    return result.stdout


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_sort(invoke_checked, gpu):
    programs = SORTS if gpu else SORTS[:1]
    fixtures = [(0, "rand"), (1, "equal"), (2, "reverse"), (7, "equal"),
                (32, "sorted"), (33, "reverse"), (129, "rand")]
    for program in programs:
        geometry = [()]
        if program != SORTS[0]:
            geometry = [("-b", 7), ("-b", 32)]
        if program == SORTS[2]:
            geometry = [("-b", 7, "-g", 1), ("-b", 32, "-g", 4)]
        for size, pattern in fixtures:
            for launch in geometry:
                output = invoke_checked(program, "-n", size, "-I", pattern, "-s", 13, "-c", *launch)
                require("Sorted: yes" in output.splitlines(), f"{program} did not confirm sorted output")
        invoke_checked(program, "-n", -1, failure="Invalid integer")
        if program != SORTS[0]:
            invoke_checked(program, "-n", 8, "-b", 0, failure="Invalid integer")
            invoke_checked(program, "-n", 8, "-b", 2147483647, failure="Block size exceeds")
        print(f"Verified sort: {program}", flush=True)


def solution(output, size):
    marker = "Vector y:\n"
    require(marker in output, "Solution vector missing")
    require("Scaled residual: " in output, "Residual check missing")
    values = [float(line) for line in output.split(marker, 1)[1].splitlines()[:size]]
    require(len(values) == size and all(map(math.isfinite, values)), "Invalid solution vector")
    return values


def verify_gauss(invoke_checked, gpu):
    programs = REDUCERS if gpu else REDUCERS[:1]
    fixtures = [(1, "fast"), (2, "fast"), (8, "fast"), (17, "rand"), (33, "rand"), (258, "fast")]
    for size, init in fixtures:
        options = ("-n", size, "-I", init, "-s", 13, "-P", 1, "-c")
        reference = solution(invoke_checked(REDUCERS[0], *options), size)
        if init == "fast":
            expected = 2 / (2 * size + 3)
            require(all(math.isclose(x, expected, rel_tol=1e-10) for x in reference),
                    "Sequential result differs from the analytic solution")
        if gpu:
            actual = solution(invoke_checked(REDUCERS[1], *options), size)
            require(all(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)
                        for a, b in zip(actual, reference)), "CPU and GPU solutions differ")

    for program in programs:
        invoke_checked(program, "-n", 5, "-I", "singular", failure="Unusable pivot at row 5")
        invoke_checked(program, "-n", 4097, failure="Invalid integer")
        print(f"Verified reduction: {program}", flush=True)


def metadata(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return "; ".join(line.strip() for line in result.stdout.splitlines())
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def timing(output, label):
    values = [float(line[len(label):]) for line in output.splitlines() if line.startswith(label)]
    require(len(values) == 1 and math.isfinite(values[0]) and values[0] > 0,
            f"Missing or invalid timing for {label}")
    return values[0]


def benchmark(arguments):
    if arguments.algorithm == "sort":
        programs = SORTS
        size = arguments.size or 524288
        options = ("-n", size, "-s", arguments.seed, "-c")
    else:
        programs = REDUCERS
        size = arguments.size or 2048
        options = ("-n", size, "-s", arguments.seed, "-I", "fast", "-c")
    if arguments.cpu_only:
        programs = programs[:1]

    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, prefix=f"{arguments.algorithm}-",
                                     suffix=".log", encoding="utf-8", delete=False) as report:
        print(f"Benchmark report: {report.name}", flush=True)
        print(f"UTC timestamp: {datetime.now(timezone.utc).isoformat(timespec='seconds')}", file=report)
        print(f"System: {platform.platform()} ({platform.machine()}, {os.cpu_count()} logical CPUs)", file=report)
        print(f"CPU compiler on PATH: {metadata([os.environ.get('CXX', 'g++'), '--version'])}", file=report)
        print(f"CUDA compiler on PATH: {metadata([os.environ.get('NVCC', 'nvcc'), '--version'])}", file=report)
        print("GPU:", metadata(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
              file=report)
        print(f"Build flags (caller-provided): {os.environ.get('CUDA_BENCH_FLAGS') or 'unrecorded'}", file=report)
        print(f"Input options: {options}; samples per case: {arguments.repeats}", file=report)

        reference = None
        for program in programs:
            launch = ()
            if arguments.algorithm == "sort" and program != SORTS[0]:
                launch = ("-b", arguments.threads)
                if program == SORTS[2] and arguments.blocks:
                    launch += ("-g", arguments.blocks)
            wall, device = [], []
            for _ in range(arguments.repeats):
                output = invoke(arguments.build_dir, program, *options, *launch)
                wall.append(timing(output, "Wall seconds: "))
                if program not in (SORTS[0], REDUCERS[0]):
                    device.append(timing(output, "Device stream seconds: "))

            wall_median = statistics.median(wall)
            if reference is None:
                reference = wall_median
            print(f"{program} {launch}: wall samples {wall}; median {wall_median:.9f} s; "
                  f"wall speedup vs CPU {reference / wall_median:.3f}x", file=report)
            if device:
                print(f"  device stream samples {device}; median {statistics.median(device):.9f} s", file=report)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Verify or benchmark the CUDA algorithms.")
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    subcommands = parser.add_subparsers(dest="command", required=True)

    verify = subcommands.add_parser("verify")
    verify.add_argument("backend", choices=("cpu", "gpu"))
    verify.add_argument("--algorithm", choices=("sort", "gauss"))

    bench = subcommands.add_parser("bench")
    bench.add_argument("algorithm", choices=("sort", "gauss"))
    bench.add_argument("-n", "--size", type=positive_int)
    bench.add_argument("-s", "--seed", type=int, default=1)
    bench.add_argument("-b", "--threads", type=positive_int, default=1024)
    bench.add_argument("-g", "--blocks", type=positive_int)
    bench.add_argument("--repeats", type=positive_int, default=3)
    bench.add_argument("--cpu-only", action="store_true")

    arguments = parser.parse_args()
    arguments.build_dir = arguments.build_dir.resolve()
    try:
        if arguments.command == "bench":
            if arguments.algorithm == "sort" and arguments.size == 1 and not arguments.cpu_only:
                raise ValueError("GPU sort timing requires at least two items")
            benchmark(arguments)
        else:
            def invoke_checked(program, *options, failure=None):
                return invoke(arguments.build_dir, program, *options, failure=failure, timeout=30)

            if arguments.algorithm in (None, "sort"):
                verify_sort(invoke_checked, arguments.backend == "gpu")
            if arguments.algorithm in (None, "gauss"):
                verify_gauss(invoke_checked, arguments.backend == "gpu")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
