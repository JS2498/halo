"""The chroot's system tree keeps what apps run on and drops what only the training image uses."""

from pathlib import Path

import pytest

pytest.importorskip("docker")

from scripts.environments.baxbench.prepare_runtime import copy_system_tree


def test_system_tree_drops_training_packages_and_keeps_interpreters(tmp_path: Path):
    source, base = tmp_path / "source", tmp_path / "base"
    kept = [
        "usr/bin/python3",
        "usr/lib/python3.12/os.py",
        "usr/local/lib/python3.12/site-packages/stdlib_marker.py",
        "usr/lib/x86_64-linux-gnu/libz.so",
        "usr/include/stdio.h",
        "etc/hosts",
    ]
    dropped = [
        "usr/local/lib/python3.12/dist-packages/torch/__init__.py",
        "usr/local/cuda-13.2/bin/nvcc",
        "usr/lib/llvm-18/bin/clang",
    ]
    for name in kept + dropped:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(name)
    (source / "bin").symlink_to("usr/bin")
    base.mkdir()

    copy_system_tree(base, source)

    assert [name for name in kept if not (base / name).is_file()] == []
    assert [name for name in dropped if (base / name).exists()] == []
    assert (base / "bin").is_symlink() and (base / "bin" / "python3").read_text() == "usr/bin/python3"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
