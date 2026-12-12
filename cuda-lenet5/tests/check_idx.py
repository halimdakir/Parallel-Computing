from pathlib import Path
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory


IMAGE_SIZE = 28 * 28


def write_split(directory, split, labels):
    images = pack(">IIII", 2051, len(labels), 28, 28)
    for index in range(len(labels)):
        images += bytes((i * (11 + index)) % 256 for i in range(IMAGE_SIZE))
    (directory / f"{split}-images-idx3-ubyte").write_bytes(images)
    (directory / f"{split}-labels-idx1-ubyte").write_bytes(pack(">II", 2049, len(labels)) + labels)


def run(executable, directory, *options):
    return subprocess.run(
        [str(executable), "--data-dir", str(directory), "--batch-size", "2", *options],
        capture_output=True, text=True, timeout=30,
    )


def main():
    executable = Path(sys.argv[1]).resolve()
    with TemporaryDirectory(prefix="lenet-idx-", dir=executable.parent) as path:
        directory = Path(path)
        write_split(directory, "train", bytes((0, 3, 5)))
        write_split(directory, "t10k", bytes((0, 3, 5)))

        result = run(executable, directory, "--seed", "42")
        assert result.returncode == 0, result.stderr
        assert "Train images: 3" in result.stdout and "Test images: 3" in result.stdout
        matrix = result.stdout.split("Confusion matrix (rows true, columns predicted):\n")[1]
        rows = [list(map(int, row.split())) for row in matrix.splitlines()[:10]]
        assert len(rows) == 10 and all(len(row) == 10 for row in rows)
        assert [sum(row) for row in rows] == [1, 0, 0, 1, 0, 1, 0, 0, 0, 0]
        diagonal = sum(row[index] for index, row in enumerate(rows))
        assert f"Accuracy: {diagonal} / 3 " in result.stdout
        assert result.stdout.split("Confusion matrix")[1].split("Classification")[0] == (
            run(executable, directory, "--seed", "42").stdout.split("Confusion matrix")[1].split("Classification")[0]
        )

        assert run(executable, directory, "--train-limit", "4").returncode
        labels = directory / "train-labels-idx1-ubyte"
        original = labels.read_bytes()
        for malformed, message in (
            (pack(">II", 2051, 3) + original[8:], "invalid IDX header"),
            (pack(">II", 2049, 2) + original[8:], "invalid IDX header"),
            (original[:-1], "IDX file length"),
            (original + b"\x00", "IDX file length"),
            (original[:-1] + bytes((10,)), "label is outside"),
        ):
            labels.write_bytes(malformed)
            rejected = run(executable, directory)
            assert rejected.returncode and message in rejected.stderr, rejected
        labels.write_bytes(original)
        images = directory / "train-images-idx3-ubyte"
        contents = images.read_bytes()
        images.write_bytes(pack(">IIII", 2051, 3, 28, 27) + contents[16:])
        rejected = run(executable, directory)
        assert rejected.returncode and "invalid IDX header" in rejected.stderr, rejected

    print("IDX validation, partial batches, repeatability and confusion matrix checks passed.")


if __name__ == "__main__":
    main()
