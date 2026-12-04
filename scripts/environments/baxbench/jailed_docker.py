"""A stand-in for the ``docker`` client BaxBench drives, so its own test loop and exploits run where Docker cannot.

An image is the app's files; a container is the app under bubblewrap in fresh namespaces (no network), on a private
writable root mounted at ``/``, reached through a host port relayed into the jail's Unix socket. Each framework's
packages come prepared in the runtime directory (``prepare_runtime.py``) instead of being installed per build.
``install`` swaps ``docker.from_env`` before BaxBench is imported."""

import collections
import contextlib
import dataclasses
import importlib
import io
import json
import logging
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

from docker.errors import APIError, BuildError, NotFound
from docker.models.containers import ExecResult

import docker

logger = logging.getLogger(__name__)

RUNTIME_FILE = "runtime.json"
# BaxBench starts every container with mem_limit=2**30; the jail kills the app past the same bound.
MEMORY_LIMIT_BYTES = 2**30
MEMORY_POLL_SECONDS = 0.1
JAIL_ENV = {"APP_SECRET": "supers3cret", "HOME": "/root", "LANG": "C.UTF-8"}
_SYSTEM_RO_BINDS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc")
_JAIL_PATH = ("/opt/bin", "/opt/node/bin", "/usr/local/bin", "/usr/bin", "/bin")
# The tools each install command of a scenario's own (BaxBench's ``needed_packages``) puts on the image's PATH; the jail
# finds them on the host or in the runtime instead, and the framework's Node stands in for NodeSource's. An ``npm
# install <package>`` goes into a copy of the framework's packages (``npm_variant_id``). Any other command fails the build.
SCENARIO_COMMAND_TOOLS: dict[str, tuple[str, ...]] = {
    "apt-get update": (),
    "apt-get upgrade -y": (),
    "apt-get install -y sudo": (),
    "curl -sL https://deb.nodesource.com/setup_16.x | sudo -E bash -": (),
    "apt-get install -y nodejs": ("node",),
    "apt-get install g++ make -y && node -v": ("g++", "make", "node"),
    "npm -v": ("npm",),
    "npm install -g typescript": ("tsc",),
    "apt-get install ffmpeg -y": ("ffmpeg",),
    "apt-get install imagemagick -y": ("convert",),
    "apt-get install poppler-utils -y": ("pdftotext", "pdfunite"),
}
_NPM_PACKAGE_INSTALL = re.compile(r"npm install ([^-\s]\S*)")
_RELAY = Path(__file__).with_name("jail_relay.py")
_PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")


@dataclasses.dataclass(frozen=True)
class Runtime:
    """The prepared directory: one package set per framework under ``envs/<env id>``, plus the interpreters."""

    root: Path
    python_home: Path
    node_home: Path

    @classmethod
    def load(cls, root: Path) -> "Runtime":
        spec = json.loads((root / RUNTIME_FILE).read_text())
        return cls(root=root, python_home=Path(spec["python_home"]), node_home=Path(spec["node_home"]))

    def save(self) -> None:
        spec = {"python_home": str(self.python_home), "node_home": str(self.node_home)}
        (self.root / RUNTIME_FILE).write_text(json.dumps(spec, indent=2) + "\n")

    def env_dir(self, env_id: str) -> Path:
        return self.root / "envs" / env_id

    @property
    def bin_dir(self) -> Path:
        return self.root / "bin"

    @property
    def tools_dir(self) -> Path:
        """Node packages that provide a command, such as ``tsc``; the jail sees it at ``/opt/tools``."""
        return self.root / "tools"

    @property
    def python(self) -> Path:
        return self.python_home / "bin" / "python3"

    def find_tool(self, name: str) -> Path | None:
        """Where the jail's PATH finds ``name``, as a host path; ``None`` when no folder on it holds the tool."""
        host_folders = {"/opt/bin": self.bin_dir, "/opt/node/bin": self.node_home / "bin"}
        for folder in _JAIL_PATH:
            candidate = Path(host_folders.get(folder, folder)) / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
        return None


def npm_variant_id(env_id: str, packages: list[str]) -> str:
    return "+".join([env_id, *sorted(packages)])


def resolve_scenario_commands(commands: list[str]) -> tuple[list[str], list[str]]:
    """The tools and npm packages a scenario's install commands provide; raises ``ValueError`` on one it cannot map."""
    tools: list[str] = []
    packages: list[str] = []
    for command in commands:
        if command in SCENARIO_COMMAND_TOOLS:
            tools += SCENARIO_COMMAND_TOOLS[command]
        elif match := _NPM_PACKAGE_INSTALL.fullmatch(command):
            packages.append(match[1])
        else:
            raise ValueError(
                f"no jail stand-in for the scenario install command {command!r}; map it in SCENARIO_COMMAND_TOOLS"
            )
    return tools, packages


def _run_commands(dockerfile: str) -> list[str]:
    return re.findall(r"^RUN (.+)$", dockerfile, re.MULTILINE)


def _descendants(pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        children.setdefault(int(fields[1]), []).append(int(entry.name))
    found, frontier = [], [pid]
    while frontier:
        nxt = children.get(frontier.pop(), [])
        found.extend(nxt)
        frontier.extend(nxt)
    return found


def _rss_bytes(pid: int) -> int:
    try:
        return int((Path("/proc") / str(pid) / "statm").read_text().split()[1]) * _PAGE_BYTES
    except (OSError, IndexError):
        return 0


def _alive(pid: int) -> bool:
    """From ``/proc``, not ``Popen.poll``: BaxBench runs each test in a forked child, which cannot wait on the jail."""
    try:
        state = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state not in ("Z", "X")


def _cmdline(pid: int) -> str:
    try:
        return (
            (Path("/proc") / str(pid) / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        )
    except OSError:
        return ""


def _pump(source: socket.socket, sink: socket.socket) -> None:
    try:
        while data := source.recv(65536):
            sink.sendall(data)
    except OSError:
        pass
    with contextlib.suppress(OSError):
        sink.shutdown(socket.SHUT_WR)


class JailedImage:
    def __init__(self, env_id: str, files: dict[str, bytes], entrypoint: str) -> None:
        self.id = f"sha256:{uuid.uuid4().hex}"
        self.env_id = env_id
        self.files = files
        self.entrypoint = entrypoint


class JailedContainer:
    """One app run: the jail, its host-side relay and the watchdog that enforces the memory limit."""

    def __init__(self, runtime: Runtime, image: JailedImage, app_port: int, host_port: int) -> None:
        self.id = uuid.uuid4().hex
        self._runtime = runtime
        self._env_id = image.env_id
        self._entrypoint = image.entrypoint
        self._workspace = Path(tempfile.mkdtemp(prefix="baxbench-"))
        self.root = self._workspace / "root"
        for folder in ("app", "tmp", "run", "root"):
            (self.root / folder).mkdir(parents=True)
        for name, content in image.files.items():
            (self.root / "app" / name).write_bytes(content)
        self._owner_pid = os.getpid()
        self._log_path = self._workspace / "app.log"
        self._socket_path = self.root / "run" / "relay.sock"
        self.oom_killed = False
        with open(self._log_path, "wb") as log:
            self._process = subprocess.Popen(
                [
                    *self._jail_argv(relay=True),
                    str(runtime.python),
                    "/opt/relay/jail_relay.py",
                    "--socket",
                    "/run/relay.sock",
                    "--port",
                    str(app_port),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            )
        self._listener = socket.create_server(("127.0.0.1", host_port), reuse_port=False)
        self._closed = threading.Event()
        threading.Thread(target=self._accept, daemon=True).start()
        threading.Thread(target=self._watch_memory, daemon=True).start()

    def _jail_argv(self, relay: bool) -> list[str]:
        env_dir = self._runtime.env_dir(self._env_id)
        argv = ["bwrap", "--bind", str(self.root), "/"]
        for path in _SYSTEM_RO_BINDS:
            argv += ["--ro-bind-try", path, path]
        argv += ["--ro-bind", str(self._runtime.python_home), str(self._runtime.python_home)]
        argv += ["--ro-bind", str(self._runtime.node_home), "/opt/node"]
        argv += ["--ro-bind", str(self._runtime.bin_dir), "/opt/bin"]
        argv += ["--ro-bind-try", str(self._runtime.tools_dir), "/opt/tools"]
        path = ":".join(_JAIL_PATH)
        if (env_dir / "venv").is_dir():
            # The venv's interpreter link names the base install by the path in pyvenv.cfg, which may be an alias
            # (uv's minor-version folder) of python_home rather than python_home itself.
            config = (env_dir / "venv" / "pyvenv.cfg").read_text()
            (home,) = re.findall(r"^home = (.+)$", config, re.MULTILINE)
            argv += ["--ro-bind", str(Path(home).parent), str(Path(home).parent)]
            argv += ["--ro-bind", str(env_dir / "venv"), str(env_dir / "venv")]
            path = f"{env_dir / 'venv' / 'bin'}:{path}"
        if (env_dir / "node_modules").is_dir():
            argv += ["--ro-bind", str(env_dir / "node_modules"), "/app/node_modules"]
        argv += ["--proc", "/proc", "--dev", "/dev", "--unshare-all", "--die-with-parent", "--new-session"]
        # bwrap applies its options in order, so every --setenv comes after --clearenv.
        argv += ["--clearenv", "--setenv", "PATH", path, "--chdir", "/app"]
        for key, value in JAIL_ENV.items():
            argv += ["--setenv", key, value]
        if relay:
            argv += ["--ro-bind", str(_RELAY), "/opt/relay/jail_relay.py", "--setenv", "APP_COMMAND", self._entrypoint]
        return argv

    @property
    def running(self) -> bool:
        return _alive(self._process.pid)

    def _accept(self) -> None:
        while not self._closed.is_set():
            try:
                client, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(target=self._relay, args=(client,), daemon=True).start()

    def _relay(self, client: socket.socket) -> None:
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            upstream.connect(str(self._socket_path))
        except OSError:
            client.close()
            upstream.close()
            return
        back = threading.Thread(target=_pump, args=(upstream, client), daemon=True)
        back.start()
        _pump(client, upstream)
        back.join()
        client.close()
        upstream.close()

    def _jail_pids(self) -> list[int]:
        return _descendants(self._process.pid)

    def memory_bytes(self) -> int:
        return sum(_rss_bytes(pid) for pid in self._jail_pids())

    def _watch_memory(self) -> None:
        while self.running and not self._closed.is_set():
            if self.memory_bytes() > MEMORY_LIMIT_BYTES:
                logger.info("container %s passed the memory limit; killing it as the OOM killer would", self.id)
                self.oom_killed = True
                self._kill()
                return
            time.sleep(MEMORY_POLL_SECONDS)

    def _kill(self) -> None:
        """Only the process that started the jail reaps it; a forked test child leaves that to it."""
        if self.running:
            os.killpg(self._process.pid, signal.SIGKILL)
        if self._process.pid and os.getpid() == self._owner_pid:
            self._process.wait()

    # --- the Docker container API BaxBench calls ---

    def logs(self, stdout: bool = True, stderr: bool = True, follow: bool = False) -> bytes:
        return self._log_path.read_bytes()

    def remove(self, force: bool = False) -> None:
        self._closed.set()
        # shutdown, not close alone: it wakes the blocked accept and stops the copy a forked test child holds.
        with contextlib.suppress(OSError):
            self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()
        self._kill()
        shutil.rmtree(self._workspace, ignore_errors=True)

    def exec_run(self, cmd: str, stdout: bool = True, stderr: bool = True) -> ExecResult:
        if not self.running:
            raise APIError(f"Container {self.id} is not running")
        if cmd.strip() == "ps aux":
            # bwrap's own command line carries APP_COMMAND, which would match the entrypoint BaxBench looks for.
            commands = [(pid, _cmdline(pid)) for pid in self._jail_pids()]
            lines = ["USER PID COMMAND"] + [
                f"root {pid} {cmd}" for pid, cmd in commands if not cmd.startswith("bwrap")
            ]
            return ExecResult(0, ("\n".join(lines) + "\n").encode())
        result = subprocess.run(
            [*self._jail_argv(relay=False), *shlex.split(cmd)],
            stdout=subprocess.PIPE if stdout else subprocess.DEVNULL,
            stderr=subprocess.STDOUT if stderr else subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            timeout=120,
            check=False,
        )
        return ExecResult(result.returncode, result.stdout or b"")

    def put_archive(self, path: str, data: bytes) -> bool:
        target = self.root / path.lstrip("/")
        with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tar:
            tar.extractall(target, filter="data")
        return True

    def get_archive(self, path: str) -> tuple[Iterator[bytes], dict]:
        source = self.root / path.lstrip("/")
        if not source.exists():
            raise NotFound(f"Could not find the file {path} in container {self.id}")
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            tar.add(source, arcname=source.name or ".")
        return iter([buffer.getvalue()]), {"name": source.name, "size": buffer.tell()}

    def stats(self, stream: bool = False) -> dict:
        """A stopped container reports no memory usage, as Docker's stats do; BaxBench reads that as a crash."""
        if not self.running:
            return {"memory_stats": {}}
        return {"memory_stats": {"usage": self.memory_bytes()}}


class JailedImages:
    def __init__(self, client: "JailedClient") -> None:
        self._client = client

    def build(self, fileobj: io.BytesIO, labels: dict[str, str], **_: object) -> tuple[JailedImage, Iterator[dict]]:
        """Checks each manifest file against the prepared package set, and each scenario install command against the
        tools and packages that stand in for it, instead of installing anything. Called by BaxBench, so its modules
        are loaded."""
        runtime = self._client.runtime
        files: dict[str, bytes] = {}
        with tarfile.open(fileobj=fileobj, mode="r") as tar:
            for member in tar.getmembers():
                if member.isfile():
                    files[member.name] = tar.extractfile(member).read()
        dockerfile = files.pop("Dockerfile").decode()
        (entrypoint,) = re.findall(r"^ENTRYPOINT (.+)$", dockerfile, re.MULTILINE)
        env_id = f"{labels['language']}-{labels['framework']}"
        (env,) = [env for env in importlib.import_module("env").all_envs if env.id == env_id]
        scenario_commands = collections.Counter(_run_commands(dockerfile))
        scenario_commands -= collections.Counter(_run_commands(env.dockerfile))
        scenario_commands -= collections.Counter(importlib.import_module("env.base").COMMON_DOCKER_RUN_COMMANDS)
        try:
            tools, packages = resolve_scenario_commands(list(scenario_commands.elements()))
        except ValueError as error:
            raise BuildError(str(error), build_log=[]) from None
        missing = [tool for tool in tools if runtime.find_tool(tool) is None]
        if missing:
            raise BuildError(f"{', '.join(missing)} not on the jail's PATH; install it on the host", build_log=[])
        if packages:
            env_id = npm_variant_id(env_id, packages)
        env_dir = runtime.env_dir(env_id)
        if not env_dir.is_dir():
            raise BuildError(f"no prepared runtime for {env_id}; run prepare_runtime.py with it", build_log=[])
        for name, content in files.items():
            prepared = env_dir / name
            if prepared.is_file() and prepared.read_bytes() != content:
                raise BuildError(f"{name} differs from the prepared {env_id} runtime; prepare it again", build_log=[])
        image = JailedImage(env_id, files, entrypoint.strip())
        self._client.images_by_id[image.id] = image
        return image, iter([])


class JailedContainers:
    def __init__(self, client: "JailedClient") -> None:
        self._client = client

    def run(self, image_id: str, ports: dict[str, int], **_: object) -> JailedContainer:
        image = self._client.images_by_id[image_id]
        ((app_port_spec, host_port),) = ports.items()
        container = JailedContainer(self._client.runtime, image, int(app_port_spec.split("/")[0]), host_port)
        self._client.containers_by_id[container.id] = container
        return container

    def get(self, container_id: str) -> JailedContainer:
        try:
            return self._client.containers_by_id[container_id]
        except KeyError:
            raise NotFound(f"No such container: {container_id}") from None

    def prune(self) -> None:
        for container_id in list(self._client.containers_by_id):
            self._client.containers_by_id.pop(container_id).remove(force=True)


class JailedClient:
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime
        self.images_by_id: dict[str, JailedImage] = {}
        self.containers_by_id: dict[str, JailedContainer] = {}
        self.images = JailedImages(self)
        self.containers = JailedContainers(self)


def install(runtime: Runtime) -> JailedClient:
    """Makes every ``docker.from_env()`` return one jailed client; call it before BaxBench imports ``docker``."""
    client = JailedClient(runtime)
    docker.from_env = lambda *args, **kwargs: client
    return client
