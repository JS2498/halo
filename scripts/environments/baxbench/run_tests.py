"""Run BaxBench's own test mode with every app under bubblewrap instead of Docker. Every flag after ``--`` goes to
BaxBench's ``main.py`` unchanged (``--mode test --models ... --results_dir ...``)."""

import argparse
import runpy
import sys
from pathlib import Path

from scripts.environments.baxbench.jailed_docker import Runtime, install


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baxbench_src", type=Path, required=True, help="BaxBench's src directory")
    parser.add_argument("--runtime_dir", type=Path, required=True, help="made by prepare_runtime.py")
    parser.add_argument("baxbench_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    install(Runtime.load(args.runtime_dir.resolve()))
    src = args.baxbench_src.resolve()
    sys.path.insert(0, str(src))
    sys.argv = [str(src / "main.py"), *[a for a in args.baxbench_args if a != "--"]]
    runpy.run_path(str(src / "main.py"), run_name="__main__")


if __name__ == "__main__":
    main()
