import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import shlex
import statistics
import subprocess


ROOT = Path(__file__).resolve().parent
TIMING_PREFIX = "Algorithm seconds: "


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def thread_counts(value):
    threads = {positive_int(token) for token in value.split()}
    if not threads:
        raise argparse.ArgumentTypeError("expected one or more thread counts")
    return sorted(threads | {1})


def cpu_description():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def compiler_description():
    compiler = os.environ.get("CC", "gcc")
    try:
        version = subprocess.run(
            [*shlex.split(compiler), "--version"], capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (OSError, ValueError, subprocess.CalledProcessError):
        return f"{compiler} (version unavailable)"
    return version[0] if version else compiler


def measure(program, options, prefix, repeats):
    suffix = ".exe" if os.name == "nt" else ""
    executable = ROOT / (program + suffix)
    if not executable.is_file():
        raise ValueError(f"{executable.name} is missing. Build pthreads before benchmarking.")

    samples = []
    for _ in range(repeats):
        run = subprocess.run(
            [*prefix, str(executable), *options, "-T"], capture_output=True, text=True
        )
        if run.returncode:
            raise ValueError(f"{program} exited with status {run.returncode}: {run.stderr.strip()}")

        timings = [
            line[len(TIMING_PREFIX):] for line in run.stdout.splitlines()
            if line.startswith(TIMING_PREFIX)
        ]
        if len(timings) != 1:
            raise ValueError(f"{program} returned no unique timing. Rebuild the benchmark executables.")
        seconds = float(timings[0])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{program} returned a non-positive or invalid timing. Try a larger input.")
        samples.append(seconds)

    return samples


def benchmark(arguments, repeats, prefix):
    if arguments.algorithm == "gauss":
        if arguments.size > 4096 or max(arguments.threads) > 64:
            raise ValueError("Gaussian elimination supports sizes up to 4096 and 64 threads")
        name = "gaussian"
        options = ["-n", str(arguments.size), "-I", arguments.initialization, "-P", "0"]
    else:
        name = "qsort"
        options = ["-n", str(arguments.size), "-s", str(arguments.seed)]

    print(f"Algorithm: {name}")
    print(f"UTC timestamp: {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print(f"System: {platform.platform()}")
    print(f"CPU: {cpu_description()}")
    print(f"Logical CPUs: {os.cpu_count()}")
    if hasattr(os, "sched_getaffinity"):
        print(f"Available logical CPUs: {len(os.sched_getaffinity(0))}")
    print(f"Command prefix: {shlex.join(prefix) if prefix else 'none'}")
    print(f"Compiler on PATH (CC): {compiler_description()}")
    print(f"Build flags (caller-provided): {os.environ.get('BENCH_BUILD_FLAGS') or 'unrecorded'}")
    print(f"Input options: {shlex.join(options)}")
    print(f"Repetitions per case: {repeats}")
    print("Timer: monotonic wall time around the algorithm, including worker management", flush=True)

    serial = measure(f"{name}_seq", options, prefix, repeats)
    parallel = {
        threads: measure(f"{name}_par", [*options, "-t", str(threads)], prefix, repeats)
        for threads in arguments.threads
    }
    serial_median = statistics.median(serial)
    single_median = statistics.median(parallel[1])

    print("case,threads,median_seconds,speedup_vs_serial,speedup_vs_pthreads_1,samples_seconds")
    for case, threads, samples in [
        ("serial", 1, serial),
        *(("pthreads", count, runs) for count, runs in parallel.items()),
    ]:
        median = statistics.median(samples)
        runs = " ".join(f"{sample:.9f}" for sample in samples)
        print(f"{case},{threads},{median:.9f},{serial_median / median:.3f},{single_median / median:.3f},{runs}")


def main():
    parser = argparse.ArgumentParser(description="Measure the pthreads algorithms on matching inputs.")
    algorithms = parser.add_subparsers(dest="algorithm", required=True)

    gauss = algorithms.add_parser("gauss")
    gauss.add_argument("size", type=positive_int, nargs="?", default=2048)
    gauss.add_argument("threads", type=thread_counts, nargs="?", default="1 2 4 8 16")
    gauss.add_argument("initialization", choices=("fast", "rand"), nargs="?", default="fast")

    qsort = algorithms.add_parser("qsort")
    qsort.add_argument("threads", type=thread_counts, nargs="?", default="1 2 4 8 16")
    qsort.add_argument("size", type=positive_int, nargs="?", default=67108864)
    qsort.add_argument("seed", type=int, nargs="?", default=1)

    arguments = parser.parse_args()
    try:
        repeats = positive_int(os.environ.get("BENCH_REPEATS", "3"))
        prefix = shlex.split(os.environ.get("TASKSET", ""))
        benchmark(arguments, repeats, prefix)
    except (argparse.ArgumentTypeError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
