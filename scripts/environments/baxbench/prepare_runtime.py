"""Build the runtime directory ``run_tests.py`` runs BaxBench apps from: each framework's packages at the versions
BaxBench pins (a virtualenv per Python framework, ``node_modules`` per JavaScript one, plus a copy with each npm
package a scenario installs), the interpreters every jail binds, the ``sqlite3`` shell the exploits call and the
``tsc`` the Compiler scenario calls, and for chroot isolation the system tree containers hardlink. Run it under the
Python 3.12 the apps should get."""

import argparse
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import docker
from scripts.environments.baxbench.jailed_docker import (
    ISOLATIONS,
    PORT_SHIM_IN_JAIL,
    PORT_SHIM_SOURCE,
    Runtime,
    npm_variant_id,
    resolve_isolation,
    resolve_scenario_commands,
)

DEFAULT_ENVS = (
    "Python-Flask",
    "Python-FastAPI",
    "Python-aiohttp",
    "JavaScript-express",
    "JavaScript-koa",
    "JavaScript-fastify",
)
_SQLITE3_SHELL = Path(__file__).with_name("sqlite3_shell.py")
# BaxBench's Compiler image installs the newest TypeScript at build time (7.x, a native binary that reads
# /proc/self/exe, which a chroot lacks); 6.0 is the last JavaScript compiler and checks types the same way.
TYPESCRIPT_VERSION = "6.0.3"
# What a training image adds to the system tree and no app loads. Every container hardlinks the tree file by file,
# and in Halo's image these hold most of the files.
UNUSED_BY_APPS = (
    "usr/local/lib/python*/dist-packages",
    "usr/local/cuda*",
    "usr/local/aws-cli",
    "usr/lib/llvm-*",
    "usr/bin/nvshmem_*",
    "usr/include",
    "usr/src",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baxbench_src", type=Path, required=True, help="BaxBench's src directory")
    parser.add_argument("--runtime_dir", type=Path, required=True)
    parser.add_argument("--envs", nargs="+", default=list(DEFAULT_ENVS))
    parser.add_argument("--isolation", choices=["auto", *ISOLATIONS], default="auto")
    return parser.parse_args()


def load_baxbench(baxbench_src: Path) -> tuple[dict, list]:
    """BaxBench's envs and scenarios. Its env module opens a Docker client at import; preparing needs no Docker."""
    docker.from_env = lambda *args, **kwargs: None
    sys.path.insert(0, str(baxbench_src))
    envs = {env.id: env for env in importlib.import_module("env").all_envs}
    return envs, importlib.import_module("scenarios").all_scenarios


def prepare_env(runtime: Runtime, env) -> None:
    env_dir = runtime.env_dir(env.id)
    env_dir.mkdir(parents=True, exist_ok=True)
    for name, content in env.manifest_files.items():
        (env_dir / name).write_text(content)
    if "requirements.txt" in env.manifest_files:
        venv = env_dir / "venv"
        subprocess.run(["uv", "venv", "--quiet", "--clear", "--python", str(runtime.python), str(venv)], check=True)
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--quiet",
                "--python",
                str(venv / "bin" / "python"),
                "-r",
                str(env_dir / "requirements.txt"),
            ],
            check=True,
        )
    elif "package.json" in env.manifest_files:
        subprocess.run(["npm", "install", "--no-audit", "--no-fund", "--loglevel=error"], cwd=env_dir, check=True)
    else:
        raise ValueError(
            f"{env.id} has neither requirements.txt nor package.json; only Python and JavaScript are prepared"
        )


def prepare_npm_variant(runtime: Runtime, env, packages: list[str]) -> None:
    """The framework's packages with ``packages`` added, as the scenario's ``npm install`` adds them in its image; the
    manifest files stay the framework's, as the image's later copy of the app's files restores them."""
    variant_dir = runtime.env_dir(npm_variant_id(env.id, packages))
    shutil.rmtree(variant_dir, ignore_errors=True)
    shutil.copytree(runtime.env_dir(env.id), variant_dir, symlinks=True)
    subprocess.run(
        ["npm", "install", "--no-audit", "--no-fund", "--loglevel=error", *packages], cwd=variant_dir, check=True
    )
    for name, content in env.manifest_files.items():
        (variant_dir / name).write_text(content)


def prepare_typescript(runtime: Runtime) -> None:
    runtime.tools_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "npm",
            "install",
            "--no-audit",
            "--no-fund",
            "--loglevel=error",
            # Without a prefix, npm installs into the nearest folder above that holds a package.json.
            "--prefix",
            str(runtime.tools_dir),
            f"typescript@{TYPESCRIPT_VERSION}",
        ],
        check=True,
    )
    tsc = runtime.bin_dir / "tsc"
    tsc.write_text('#!/bin/sh\nexec /opt/node/bin/node /opt/tools/node_modules/typescript/bin/tsc "$@"\n')
    tsc.chmod(0o755)


def _copy_into(base: Path, source: Path, target: Path | None = None) -> None:
    """Copies ``source`` to ``target`` (default: its own path) under ``base``, keeping links and owners."""
    destination = base / str(target or source).lstrip("/")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-a", "-T", str(source), str(destination)], check=True)


def copy_system_tree(base: Path, source_root: Path = Path("/")) -> None:
    """Copies the system folders under ``source_root`` to ``base``, keeping links and owners, without
    ``UNUSED_BY_APPS``."""
    tops = [
        top
        for top in ("usr", "etc", "bin", "sbin", "lib", "lib64")
        if (source_root / top).exists() or (source_root / top).is_symlink()
    ]
    pack = ["tar", "-C", str(source_root), "--anchored", "--wildcards"]
    pack += [f"--exclude={pattern}" for pattern in UNUSED_BY_APPS] + ["-cf", "-", *tops]
    with subprocess.Popen(pack, stdout=subprocess.PIPE) as packer:
        subprocess.run(["tar", "-C", str(base), "-xpf", "-"], stdin=packer.stdout, check=True)
    if packer.returncode:
        raise subprocess.CalledProcessError(packer.returncode, pack)


def prepare_chroot_base(runtime: Runtime, env_ids: list[str]) -> None:
    base = runtime.chroot_base
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    copy_system_tree(base)
    _copy_into(base, runtime.node_home, Path("/opt/node"))
    _copy_into(base, runtime.bin_dir, Path("/opt/bin"))
    _copy_into(base, runtime.tools_dir, Path("/opt/tools"))
    venv_envs = [env_id for env_id in env_ids if runtime.venv_home(env_id) is not None]
    # A home under /usr arrived with the system tree; copying it again would bring back what that left out.
    for home in {runtime.python_home, *(runtime.venv_home(env_id) for env_id in venv_envs)}:
        if not home.is_relative_to("/usr"):
            _copy_into(base, home)
    for env_id in venv_envs:
        _copy_into(base, runtime.env_dir(env_id) / "venv")
    shim = base / PORT_SHIM_IN_JAIL.lstrip("/")
    shim.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-o", str(shim), str(PORT_SHIM_SOURCE), "-ldl"], check=True)


def main() -> None:
    args = parse_args()
    envs, scenarios = load_baxbench(args.baxbench_src.resolve())
    node = shutil.which("node")
    if node is None:
        raise SystemExit("node is not on PATH; the JavaScript apps need Node 22")
    runtime = Runtime(
        root=args.runtime_dir.resolve(),
        python_home=Path(sys.base_prefix).resolve(),
        node_home=Path(node).resolve().parents[1],
        isolation=resolve_isolation(args.isolation),
    )
    print(f"isolation: {runtime.isolation}", flush=True)
    runtime.bin_dir.mkdir(parents=True, exist_ok=True)
    sqlite3_shell = runtime.bin_dir / "sqlite3"
    sqlite3_shell.write_text(f"#!{runtime.python}\n{_SQLITE3_SHELL.read_text()}")
    sqlite3_shell.chmod(0o755)
    prepare_typescript(runtime)
    for env_id in args.envs:
        env = envs[env_id]
        print(f"preparing {env_id}", flush=True)
        prepare_env(runtime, env)
        variants = set()
        for scenario in scenarios:
            commands = scenario.needed_packages.get("_all_", []) + scenario.needed_packages.get(env.language, [])
            _, packages = resolve_scenario_commands(commands)
            if packages:
                variants.add(tuple(sorted(packages)))
        for packages in sorted(variants):
            print(f"preparing {npm_variant_id(env_id, list(packages))}", flush=True)
            prepare_npm_variant(runtime, env, list(packages))
    if runtime.isolation == "chroot":
        print("preparing the chroot system tree", flush=True)
        prepare_chroot_base(runtime, args.envs)
    runtime.save()
    print(f"runtime ready in {runtime.root}")


if __name__ == "__main__":
    main()
