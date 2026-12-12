import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def run(program, *options, succeeds=True):
    executable = ROOT / (program + (".exe" if os.name == "nt" else ""))
    result = subprocess.run(
        [str(executable), *map(str, options)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if (result.returncode == 0) != succeeds:
        raise AssertionError(f"{program} {options}: {result.returncode}\n{result.stderr}")
    return result.stdout


def final_system(output):
    return output.rsplit("Matrix A:\n", maxsplit=1)[1]


def check_gaussian():
    known_system = final_system(run("gaussian_seq", "-n", 2, "-I", "fast", "-P", 1))
    expected = """[  1.00,  0.40,]
[  0.00,  1.00,]
Vector b:
[  2.00,  1.20,]
Vector y:
[  0.40,  0.29,]
"""
    assert known_system.strip() == expected.strip()
    for size, initialization in ((1, "fast"), (2, "fast"), (11, "fast"), (11, "rand")):
        options = ("-n", size, "-I", initialization, "-P", 1)
        serial = final_system(run("gaussian_seq", *options))
        for threads in (1, 3, 16):
            parallel = final_system(run("gaussian_par", *options, "-t", threads))
            assert parallel == serial, (size, initialization, threads)

    for options in (("-n",), ("-n", 0), ("-n", 4097), ("-m", 0), ("-I", "unknown"), ("-P", 2)):
        run("gaussian_seq", *options, succeeds=False)
        run("gaussian_par", *options, succeeds=False)
    for threads in (0, 65, "bad"):
        run("gaussian_par", "-t", threads, succeeds=False)


def check_quicksort():
    for size in (0, 1, 2, 63, 64, 65, 4096, 524288):
        run("qsort_seq", "-n", size, "-s", 13, "-c")
        for threads in (1, 2, 4):
            run("qsort_par", "-n", size, "-s", 13, "-c", "-t", threads)
    for options in (("-n", -1), ("-s",), ("-s", "1.5")):
        run("qsort_seq", *options, succeeds=False)
        run("qsort_par", *options, succeeds=False)
    run("qsort_par", "-t", 0, succeeds=False)


def check_examples():
    assert "child thread" in run("pthreadcreate1")
    assert run("pthreadcreate2", 4).count("Greetings from child") == 4
    result = run("pthreadcreate3", 4)
    for thread in range(4):
        assert f"Child #{thread} returned {thread * thread}" in result

    assert "is $0.00." in run("bankaccount_mutex", 8)
    assert "is $-100000.00." in run("bankaccount_mutex", 3)
    run("bankaccount", 8)
    assert "Counters: 10000 10000 10000" in run("falsesharing", 10000)

    for program in ("pthreadcreate2", "pthreadcreate3", "bankaccount", "bankaccount_mutex", "falsesharing"):
        run(program, -1, succeeds=False)


if __name__ == "__main__":
    check_gaussian()
    check_quicksort()
    check_examples()
    print("Pthreads correctness checks passed.")
