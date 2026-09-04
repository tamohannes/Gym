# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Singularity/Apptainer environment for running tasks on HPC clusters.

This environment converts Docker images to Singularity .sif format and
runs a FastAPI server inside the container to handle command execution.
"""

import asyncio
import asyncio.subprocess
import fcntl
import hashlib
import os
import posixpath
import secrets
import shutil
import socket
import stat
import subprocess
import tempfile
import tomllib
from pathlib import Path

import httpx
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.environment_type import EnvironmentType
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import EnvironmentPaths, TrialPaths


class MemoryLimitExceededError(Exception):
    """Raised when a container exceeds its memory limit."""

    pass


SCIPROBE_VERIFIER_ISOLATION_PROFILE = "sciprobe-answer-json-v1"
"""Fresh-verifier profile for SciProbe tasks that submit ``/app/answer.json``."""

_SCIPROBE_OWNER_MARKER = ".sciprobe-harbor-task"
_SCIPROBE_ANSWER_PATH = "/app/answer.json"
_SCIPROBE_DEFAULT_ANSWER_MAX_BYTES = 1024 * 1024
_SCIPROBE_REQUIRED_NO_MOUNTS = frozenset({"home", "tmp", "cwd", "hostfs", "bind-paths"})
_SCIPROBE_UNSAFE_RUNTIME_ENV = frozenset(
    {
        "APPTAINER_BIND",
        "APPTAINER_BINDPATH",
        "APPTAINER_CONTAINLIBS",
        "APPTAINER_HOME",
        "APPTAINER_MOUNT",
        "APPTAINER_OVERLAY",
        "APPTAINER_WORKDIR",
        "SINGULARITY_BIND",
        "SINGULARITY_BINDPATH",
        "SINGULARITY_CONTAINLIBS",
        "SINGULARITY_HOME",
        "SINGULARITY_MOUNT",
        "SINGULARITY_OVERLAY",
        "SINGULARITY_WORKDIR",
    }
)


class SingularityEnvironment(BaseEnvironment):
    """
    Singularity-based environment for HPC clusters.

    This environment:
    1. Pulls Docker images and converts them to .sif format
    2. Runs a FastAPI server inside the container for command execution
    3. Uses bind mounts for file transfer

    Optional kwargs (via harbor_environment_kwargs):
        singularity_image_cache_dir: Path to cache .sif files
        singularity_no_mount: Comma-separated mount types to suppress
            (default "home,tmp,bind-paths"). Use "" to allow all Singularity mounts.
        workdir: Container working directory override.
        verifier_isolation_profile: Optional task-specific verifier isolation. The only
            supported value is ``sciprobe-answer-json-v1``. It starts verification in a
            fresh Singularity runtime and carries only ``/app/answer.json`` across.
        sciprobe_answer_max_bytes: Maximum answer size accepted by that profile. An
            oversized answer is converted to an empty submission so it receives a normal
            policy reward of zero rather than becoming an infrastructure failure.
    """

    def __init__(
        self,
        environment_dir: Path,
        environment_name: str,
        session_id: str,
        trial_paths: TrialPaths,
        task_env_config: EnvironmentConfig,
        singularity_image_cache_dir: Path | str | None = None,
        singularity_force_pull: bool = False,
        singularity_no_mount: str | None = None,
        workdir: str | None = None,
        verifier_isolation_profile: str | None = None,
        sciprobe_answer_max_bytes: int = _SCIPROBE_DEFAULT_ANSWER_MAX_BYTES,
        *args,
        **kwargs,
    ):
        if singularity_image_cache_dir:
            self._image_cache_dir = Path(singularity_image_cache_dir)
        else:
            self._image_cache_dir = Path(tempfile.mkdtemp(prefix="singularity_cache_"))

        self._force_pull = singularity_force_pull
        self._singularity_no_mount = singularity_no_mount
        self._workdir_override = workdir
        self._verifier_isolation_profile = verifier_isolation_profile
        if (
            isinstance(sciprobe_answer_max_bytes, bool)
            or not isinstance(sciprobe_answer_max_bytes, int)
            or sciprobe_answer_max_bytes <= 0
        ):
            raise ValueError("sciprobe_answer_max_bytes must be a positive integer")
        self._sciprobe_answer_max_bytes = sciprobe_answer_max_bytes

        # Populated only for the explicit SciProbe profile. These are initialized before
        # BaseEnvironment because its constructor calls our validation hooks.
        self._sciprobe_task_root: Path | None = None
        self._sciprobe_isolation_dir: Path | None = None
        self._sciprobe_agent_answer_path: Path | None = None
        self._sciprobe_agent_answer_fd: int | None = None
        self._sciprobe_verifier_answer_path: Path | None = None
        self._sciprobe_verifier_tests_dir: Path | None = None
        self._sciprobe_agent_verifier_dir: Path | None = None
        self._sciprobe_tests_source: Path | None = None
        self._sciprobe_answer_sha256: str | None = None
        self._sciprobe_answer_was_oversized = False
        self._runtime_phase = "agent"

        super().__init__(
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            *args,
            **kwargs,
        )

        self._server_process: asyncio.subprocess.Process | None = None
        self._server_port: int | None = None
        self._server_auth_token: str | None = None
        self._server_auth_token_path: Path | None = None
        self._runtime_executable: str | None = None
        self._staging_dir: Path | None = None
        self._sif_path: Path | None = None
        self._stream_task: asyncio.Task | None = None
        self._memory_watchdog_task: asyncio.Task | None = None
        self._http_client: httpx.AsyncClient | None = None

        self._memory_limit_bytes = self.task_env_config.memory_mb * 1024 * 1024
        self._memory_limit_exceeded: str | None = None

        self._workdir = self._resolve_workdir()

    @staticmethod
    def type() -> EnvironmentType:
        return EnvironmentType.SINGULARITY

    @property
    def is_mounted(self) -> bool:
        return True

    @property
    def supports_gpus(self) -> bool:
        return False

    @property
    def can_disable_internet(self) -> bool:
        return False

    @property
    def _is_sif_image(self) -> bool:
        """True when docker_image points to a pre-built .sif file."""
        return bool(self.task_env_config.docker_image and self.task_env_config.docker_image.endswith(".sif"))

    @property
    def _dockerfile_path(self) -> Path:
        return self.environment_dir / "Dockerfile"

    def _validate_definition(self):
        """Validate that required files and configuration exist."""
        if not self.task_env_config.docker_image:
            raise ValueError(
                "Singularity environment requires 'docker_image' in task.toml [environment]. "
                "Set it to a Docker image name (e.g. 'ubuntu:22.04') or a .sif file path."
            )

        if self._is_sif_image:
            sif_path = Path(self.task_env_config.docker_image)
            if not sif_path.exists():
                raise FileNotFoundError(
                    f".sif file not found: {sif_path}. Please convert Docker images to .sif format first."
                )
            self.logger.debug(f"Using pre-built .sif image: {sif_path}")

        if self._verifier_isolation_profile is None:
            return
        if self._verifier_isolation_profile != SCIPROBE_VERIFIER_ISOLATION_PROFILE:
            raise ValueError(
                "Unsupported verifier_isolation_profile "
                f"{self._verifier_isolation_profile!r}; expected "
                f"{SCIPROBE_VERIFIER_ISOLATION_PROFILE!r} or null"
            )
        self._validate_sciprobe_task_contract()

    @property
    def _uses_sciprobe_verifier_isolation(self) -> bool:
        return self._verifier_isolation_profile == SCIPROBE_VERIFIER_ISOLATION_PROFILE

    @staticmethod
    def _require_regular_file(path: Path, description: str) -> None:
        """Require a regular, non-symlink file without following the final component."""
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            raise ValueError(f"SciProbe isolation requires {description}: {path}") from None
        if not stat.S_ISREG(mode):
            raise ValueError(f"SciProbe isolation requires a regular {description}: {path}")

    @staticmethod
    def _require_tree_without_symlinks(root: Path, description: str) -> None:
        """Reject symlinks in a trusted tree before exposing it to Singularity."""
        try:
            root_mode = root.lstat().st_mode
        except FileNotFoundError:
            raise ValueError(f"SciProbe isolation requires {description}: {root}") from None
        if not stat.S_ISDIR(root_mode):
            raise ValueError(f"SciProbe isolation requires a directory for {description}: {root}")
        for path in root.rglob("*"):
            if stat.S_ISLNK(path.lstat().st_mode):
                raise ValueError(f"SciProbe isolation refuses symlink in {description}: {path}")

    def _validate_sciprobe_task_contract(self) -> None:
        """Require the SciProbe marker, metadata, and policy-visible file layout.

        This is a format check, not provenance authentication. The marker and TOML can be
        forged by a host-side dataset, so callers must still validate the exported bank and
        its digests before training. This profile isolates a trusted task from its policy.
        """
        if self.environment_dir.name != "environment" or self.environment_dir.is_symlink():
            raise ValueError(
                "SciProbe isolation requires environment_dir to be the task's non-symlink environment/ directory"
            )
        task_root = self.environment_dir.parent
        if task_root.is_symlink():
            raise ValueError("SciProbe isolation refuses a symlinked task root")

        marker = task_root / _SCIPROBE_OWNER_MARKER
        self._require_regular_file(marker, "exporter owner marker")
        task_toml = task_root / "task.toml"
        self._require_regular_file(task_toml, "task.toml")
        try:
            descriptor = tomllib.loads(task_toml.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"SciProbe isolation could not read task.toml: {exc}") from None
        metadata = descriptor.get("metadata")
        if not isinstance(metadata, dict) or metadata.get("source") != "sciprobe":
            raise ValueError('SciProbe isolation requires task.toml [metadata].source = "sciprobe"')

        env_files = self.environment_dir / "files"
        self._require_tree_without_symlinks(env_files, "environment/files")
        unexpected = sorted(path.name for path in env_files.iterdir() if path.name not in {"setup.sh", "data"})
        if unexpected:
            raise ValueError(
                f"SciProbe isolation only permits setup.sh and data/ in environment/files; found {unexpected}"
            )
        self._require_regular_file(env_files / "setup.sh", "environment/files/setup.sh")
        data_dir = env_files / "data"
        if data_dir.exists():
            self._require_tree_without_symlinks(data_dir, "environment/files/data")

        self._sciprobe_task_root = task_root

    def _resolve_workdir(self) -> str:
        """Resolve container workdir: kwarg > Dockerfile WORKDIR > default."""
        if self._workdir_override and self._workdir_override.strip():
            return self._workdir_override.strip()
        if self._dockerfile_path.exists():
            workdir = "/app"
            try:
                with open(self._dockerfile_path, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line.upper().startswith("WORKDIR "):
                            workdir = line.split(None, 1)[1].strip()
            except Exception:
                pass
            return workdir
        return "/app"

    def _reserve_port(self) -> tuple[socket.socket, int]:
        """Reserve a free port by keeping the socket bound.

        Returns a tuple of (socket, port). The caller must close the socket
        when ready to use the port, minimizing the race condition window.

        Uses SO_REUSEADDR so the port can be immediately reused after closing.
        """
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))  # Bind to loopback, random port
        s.listen(1)
        port = s.getsockname()[1]
        return s, port

    @staticmethod
    def _write_private_file(path: Path, payload: bytes, mode: int) -> None:
        """Create one private regular file without following or replacing a path."""
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(path, flags, mode)
        try:
            with os.fdopen(fd, "wb", closefd=False) as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            os.close(fd)
        path.chmod(mode)

    def _prepare_sciprobe_agent_runtime(self) -> None:
        """Create the only host object writable by the policy and hold its inode open."""
        if not self._uses_sciprobe_verifier_isolation or self._sciprobe_isolation_dir is not None:
            return

        isolation_dir = Path(tempfile.mkdtemp(prefix="singularity_sciprobe_"))
        answer_fd = None
        try:
            isolation_dir.chmod(0o700)
            answer_path = isolation_dir / "agent-answer.json"
            self._write_private_file(answer_path, b"", 0o600)
            answer_flags = os.O_RDONLY
            if hasattr(os, "O_CLOEXEC"):
                answer_flags |= os.O_CLOEXEC
            if hasattr(os, "O_NOFOLLOW"):
                answer_flags |= os.O_NOFOLLOW
            answer_fd = os.open(answer_path, answer_flags)

            decoy_verifier_dir = isolation_dir / "agent-verifier-logs"
            decoy_verifier_dir.mkdir(mode=0o700)
            self.trial_paths.agent_dir.mkdir(parents=True, exist_ok=True)
            self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)

            self._sciprobe_isolation_dir = isolation_dir
            self._sciprobe_agent_answer_path = answer_path
            self._sciprobe_agent_answer_fd = answer_fd
            self._sciprobe_agent_verifier_dir = decoy_verifier_dir
            self._runtime_phase = "agent"
            self._reset_sciprobe_verifier_outputs()
        except Exception:
            if answer_fd is not None:
                os.close(answer_fd)
            self._sciprobe_agent_answer_fd = None
            self._sciprobe_isolation_dir = None
            self._sciprobe_agent_answer_path = None
            self._sciprobe_agent_verifier_dir = None
            shutil.rmtree(isolation_dir, ignore_errors=True)
            raise

    def _read_sciprobe_answer(self) -> bytes:
        """Read the stopped policy's answer through the inode held before it ran."""
        if self._sciprobe_agent_answer_fd is None:
            raise RuntimeError("SciProbe answer file was not prepared")
        info = os.fstat(self._sciprobe_agent_answer_fd)
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError("SciProbe answer inode is no longer a regular file")
        if info.st_size > self._sciprobe_answer_max_bytes:
            self._sciprobe_answer_was_oversized = True
            self.logger.warning(
                "SciProbe answer exceeded %d bytes; grading it as an empty submission",
                self._sciprobe_answer_max_bytes,
            )
            return b""

        os.lseek(self._sciprobe_agent_answer_fd, 0, os.SEEK_SET)
        payload = bytearray()
        while len(payload) <= self._sciprobe_answer_max_bytes:
            chunk = os.read(
                self._sciprobe_agent_answer_fd,
                min(64 * 1024, self._sciprobe_answer_max_bytes + 1 - len(payload)),
            )
            if not chunk:
                break
            payload.extend(chunk)
        if len(payload) > self._sciprobe_answer_max_bytes:
            self._sciprobe_answer_was_oversized = True
            self.logger.warning(
                "SciProbe answer grew beyond %d bytes; grading it as an empty submission",
                self._sciprobe_answer_max_bytes,
            )
            return b""
        return bytes(payload)

    def _snapshot_sciprobe_answer(self) -> None:
        """Copy the allowlisted answer bytes to a new read-only verifier inode."""
        if self._sciprobe_verifier_answer_path is not None:
            return
        if self._sciprobe_isolation_dir is None:
            raise RuntimeError("SciProbe isolation directory was not prepared")
        payload = self._read_sciprobe_answer()
        snapshot = self._sciprobe_isolation_dir / "verifier-answer.json"
        self._write_private_file(snapshot, payload, 0o400)
        self._sciprobe_verifier_answer_path = snapshot
        self._sciprobe_answer_sha256 = hashlib.sha256(payload).hexdigest()
        os.close(self._sciprobe_agent_answer_fd)
        self._sciprobe_agent_answer_fd = None

    def _validate_sciprobe_tests_source(self, source: Path) -> Path:
        """Resolve Harbor's upload source to this task's hidden tests and reject links."""
        if self._sciprobe_task_root is None:
            raise RuntimeError("SciProbe task was not validated")
        self._require_tree_without_symlinks(source, "tests")
        expected = self._sciprobe_task_root / "tests"
        self._require_tree_without_symlinks(expected, "exported tests")
        resolved = source.resolve(strict=True)
        if resolved != expected.resolve(strict=True):
            raise ValueError(f"SciProbe isolation expected tests from {expected}, received {source}")
        return resolved

    def _snapshot_sciprobe_tests(self, source: Path) -> None:
        """Copy hidden tests after the policy runtime is gone; retries reuse this copy."""
        if self._sciprobe_verifier_tests_dir is not None:
            return
        if self._sciprobe_isolation_dir is None:
            raise RuntimeError("SciProbe isolation directory was not prepared")
        destination = self._sciprobe_isolation_dir / "verifier-tests"
        shutil.copytree(source, destination, symlinks=False)
        self._require_tree_without_symlinks(destination, "verifier tests snapshot")
        self._sciprobe_verifier_tests_dir = destination
        self._sciprobe_tests_source = source

    def _reset_sciprobe_verifier_outputs(self) -> None:
        """Clear real verifier output host-side without following planted links."""
        verifier_dir = self.trial_paths.verifier_dir
        verifier_dir.mkdir(parents=True, exist_ok=True)
        if not stat.S_ISDIR(verifier_dir.lstat().st_mode):
            raise RuntimeError(f"Verifier output path is not a directory: {verifier_dir}")
        with os.scandir(verifier_dir) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(path)
                else:
                    path.unlink()

    def _runtime_bind_specs(self) -> list[tuple[Path, str, bool]]:
        """Return ``(host, container, read_only)`` mounts for the active phase."""
        if self._staging_dir is None:
            raise RuntimeError("Singularity staging directory was not prepared")
        env_files_dir = self.environment_dir / "files"
        if not self._uses_sciprobe_verifier_isolation:
            mounts = [
                (self._staging_dir, "/staging", False),
                (self.trial_paths.verifier_dir, str(EnvironmentPaths.verifier_dir), False),
                (self.trial_paths.agent_dir, str(EnvironmentPaths.agent_dir), False),
            ]
            if env_files_dir.exists():
                mounts.append((env_files_dir, "/staging/env_files", False))
            return mounts

        if self._runtime_phase == "agent":
            if self._sciprobe_agent_answer_path is None or self._sciprobe_agent_verifier_dir is None:
                raise RuntimeError("SciProbe agent phase was not prepared")
            mounts = [
                (self._staging_dir, "/staging", False),
                (self._sciprobe_agent_answer_path, _SCIPROBE_ANSWER_PATH, False),
                (self.trial_paths.agent_dir, str(EnvironmentPaths.agent_dir), False),
                (self._sciprobe_agent_verifier_dir, str(EnvironmentPaths.verifier_dir), False),
                (env_files_dir, "/staging/env_files", True),
            ]
            return mounts

        if self._runtime_phase == "verifier":
            if self._sciprobe_verifier_answer_path is None or self._sciprobe_verifier_tests_dir is None:
                raise RuntimeError("SciProbe verifier phase was not prepared")
            return [
                (self._staging_dir, "/staging", False),
                (self._sciprobe_verifier_answer_path, _SCIPROBE_ANSWER_PATH, True),
                (self._sciprobe_verifier_tests_dir, str(EnvironmentPaths.tests_dir), True),
                (self.trial_paths.verifier_dir, str(EnvironmentPaths.verifier_dir), False),
                (env_files_dir, "/staging/env_files", True),
            ]
        raise RuntimeError(f"Unknown Singularity runtime phase: {self._runtime_phase}")

    def _runtime_bind_args(self) -> list[str]:
        """Render phase mounts as Singularity ``-B`` arguments."""
        args: list[str] = []
        for source, target, read_only in self._runtime_bind_specs():
            spec = f"{source}:{target}"
            if read_only:
                spec += ":ro"
            args.extend(["-B", spec])
        return args

    def _runtime_no_mount_args(self) -> list[str]:
        """Disable automatic host mounts, with stronger minimums for SciProbe."""
        configured = self._singularity_no_mount
        if configured is None:
            configured = "home,tmp,bind-paths"
        disabled = list(dict.fromkeys(part.strip() for part in configured.split(",") if part.strip()))
        if self._uses_sciprobe_verifier_isolation:
            disabled.extend(sorted(_SCIPROBE_REQUIRED_NO_MOUNTS - set(disabled)))
        args: list[str] = []
        for part in disabled:
            args.extend(["--no-mount", part])
        return args

    def _runtime_subprocess_env(self) -> dict[str, str] | None:
        """Drop host runtime settings that could alter or inject into the task."""
        if not self._uses_sciprobe_verifier_isolation:
            return None
        environment = os.environ.copy()
        for key in tuple(environment):
            if (
                key in _SCIPROBE_UNSAFE_RUNTIME_ENV
                or key.startswith("APPTAINERENV_")
                or key.startswith("SINGULARITYENV_")
            ):
                environment.pop(key)
        return environment

    def _runtime_environment_args(self) -> list[str]:
        """Prevent the SciProbe task from inheriting the trusted Gym process environment."""
        return ["--cleanenv"] if self._uses_sciprobe_verifier_isolation else []

    def _resolve_runtime_executable(self) -> str:
        """Choose the first installed compatible runtime, preferring Singularity."""
        if self._runtime_executable is not None:
            return self._runtime_executable
        for candidate in ("singularity", "apptainer"):
            executable = shutil.which(candidate)
            if executable:
                self._runtime_executable = executable
                return executable
        raise FileNotFoundError("Neither singularity nor apptainer is available on PATH")

    def _prepare_server_auth(self) -> tuple[str, Path]:
        """Create a one-use token file for the next in-container command server."""
        if self._staging_dir is None:
            raise RuntimeError("Singularity staging directory was not prepared")
        token = secrets.token_urlsafe(48)
        filename = f".hb-auth-{secrets.token_hex(8)}"
        host_path = self._staging_dir / filename
        self._write_private_file(host_path, token.encode("ascii"), 0o600)
        self._server_auth_token = token
        self._server_auth_token_path = host_path
        return f"/staging/{filename}", host_path

    def _discard_server_auth(self) -> None:
        """Remove any unconsumed token file and forget the host-side token."""
        if self._server_auth_token_path is not None:
            try:
                self._server_auth_token_path.unlink(missing_ok=True)
            except OSError:
                pass
        self._server_auth_token_path = None
        self._server_auth_token = None

    @staticmethod
    async def _terminate_pull_process(process: asyncio.subprocess.Process) -> None:
        """Reap a canceled image pull, escalating from TERM to KILL."""
        if process.returncode is not None:
            await process.wait()
            return
        try:
            process.terminate()
        except ProcessLookupError:
            await process.wait()
            return
        try:
            await asyncio.wait_for(process.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()

    async def _convert_docker_to_sif(self, docker_image: str) -> Path:
        """Convert a Docker image to Singularity .sif format.

        Uses file locking to prevent race conditions when multiple concurrent
        tasks try to convert the same image simultaneously.
        """
        # Create safe filename
        safe_name = docker_image.replace("/", "_").replace(":", "_")
        sif_path = self._image_cache_dir / f"{safe_name}.sif"
        lock_path = self._image_cache_dir / f"{safe_name}.sif.lock"

        # Create cache directory if needed
        self._image_cache_dir.mkdir(parents=True, exist_ok=True)

        # Quick check before acquiring lock (optimization for cached images)
        if not self._force_pull and sif_path.exists():
            self.logger.debug(f"Using cached Singularity image: {sif_path}")
            return sif_path

        # Acquire file lock to prevent concurrent conversions
        self.logger.debug(f"Acquiring lock for image conversion: {docker_image}")
        lock_file = open(lock_path, "w")
        try:
            # Run blocking flock in thread executor to avoid blocking event loop
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, lambda: fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX))
            self.logger.debug(f"Lock acquired for: {docker_image}")

            # Handle force pull - delete existing .sif if requested
            if self._force_pull and sif_path.exists():
                self.logger.debug(f"Force pull enabled, removing cached image: {sif_path}")
                sif_path.unlink()

            # Double-check after acquiring lock (another process may have created it)
            if sif_path.exists():
                self.logger.debug(f"Using cached Singularity image (created by another process): {sif_path}")
                return sif_path

            self.logger.info(f"Converting Docker image to Singularity: {docker_image}")

            # Ensure image has a tag
            if ":" not in docker_image:
                docker_image = f"{docker_image}:latest"

            # Use a temporary file for pulling, then rename atomically
            tmp_sif_path = self._image_cache_dir / f"{safe_name}.sif.tmp.{self.session_id}"

            # Pull from Docker registry
            cmd = [self._resolve_runtime_executable(), "pull", str(tmp_sif_path), f"docker://{docker_image}"]

            tmp_sif_path.unlink(missing_ok=True)
            process: asyncio.subprocess.Process | None = None
            try:
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await process.communicate()
                if process.returncode != 0:
                    error_msg = stderr.decode(errors="replace")
                    raise RuntimeError(f"Failed to convert Docker image: {error_msg}")

                # Atomically rename temp file to final path
                tmp_sif_path.rename(sif_path)
                self.logger.info(f"Created Singularity image: {sif_path}")
                return sif_path
            except BaseException:
                if process is not None:
                    cleanup_task = asyncio.create_task(self._terminate_pull_process(process))
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        await cleanup_task
                    except BaseException as cleanup_error:
                        self.logger.warning(f"Failed to reap canceled image pull: {cleanup_error}")
                tmp_sif_path.unlink(missing_ok=True)
                raise
        finally:
            # Release the lock
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()

    async def _start_server(self) -> None:
        """Start a command server and fully clean partial state on cancellation."""
        try:
            await self._start_server_impl()
        except BaseException:
            cleanup_task = asyncio.create_task(self._stop_runtime())
            try:
                await asyncio.shield(cleanup_task)
            except asyncio.CancelledError:
                await cleanup_task
            except BaseException as cleanup_error:
                self.logger.warning(f"Failed to clean partial Singularity startup: {cleanup_error}")
            raise

    async def _start_server_impl(self) -> None:
        """Start the FastAPI server inside the Singularity container.

        Uses port reservation with retry logic to handle race conditions where
        another process might grab the port between reservation and binding.
        """
        # Create staging directory for file transfers (done once, outside retry loop)
        self._staging_dir = Path(tempfile.mkdtemp(prefix="singularity_staging_"))
        self._staging_dir.chmod(0o755)
        self._memory_limit_exceeded = None

        # Copy server.py to staging with a non-obvious name to avoid being killed
        server_script = Path(__file__).parent / "server.py"
        staging_server = self._staging_dir / "_hbexec.py"
        shutil.copy(server_script, staging_server)

        # Create bootstrap script: run task setup once, then start server.
        # Server is invoked as "_hbexec.py" (non-obvious name so agent kill commands
        # like "pkill -f server.py" don't match). Python is resolved inside bootstrap
        # (venv/conda/system) and exec'd so the process can have a different name.
        bootstrap_script = self._staging_dir / "bootstrap.sh"
        bootstrap_script.write_text(
            "#!/bin/bash\n"
            "# Harbor server bootstrap - minimal plumbing then start server.\n"
            "# First arg is WORKDIR (container cwd), rest are server args.\n"
            'export WORKDIR="${1:-/app}"; shift\n'
            'export HARBOR_STAGING="/staging/env_files"\n'
            "\n"
            "# Writable tmux socket dir (/tmp may be read-only under Singularity overlay)\n"
            'mkdir -p "$WORKDIR"\n'
            'export TMUX_TMPDIR="${WORKDIR}/.tmux-sockets"\n'
            'mkdir -p "$TMUX_TMPDIR"\n'
            "\n"
            "# Run task-specific setup from staging (files are NOT auto-copied to /app;\n"
            "# setup.sh should copy what it needs via: cp $HARBOR_STAGING/file /app/)\n"
            'if [ -f "$HARBOR_STAGING/setup.sh" ]; then\n'
            '    echo "[harbor] Running task setup.sh..." >&2\n'
            '    bash "$HARBOR_STAGING/setup.sh"\n'
            "fi\n"
            "\n"
            "# Find a Python with uvicorn available\n"
            'PYTHON_EXEC=""\n'
            'for cand in "$(command -v python3 2>/dev/null)" "${WORKDIR}/.venv/bin/python3" "/usr/bin/python3" "/opt/conda/bin/python3" "/opt/miniconda3/bin/python3"; do\n'
            '  if [ -n "$cand" ] && [ -x "$cand" ] && "$cand" -c "import uvicorn" 2>/dev/null; then\n'
            '    PYTHON_EXEC="$cand"; break\n'
            "  fi\n"
            "done\n"
            'if [ -z "$PYTHON_EXEC" ]; then\n'
            '  echo "[harbor] Error: no python3 with uvicorn found. Install in Dockerfile or setup.sh" >&2\n'
            "  exit 1\n"
            "fi\n"
            "# Resolve to absolute path so Python finds venv site-packages\n"
            'if [ "${PYTHON_EXEC#/}" = "$PYTHON_EXEC" ]; then\n'
            '  PYTHON_EXEC="$(cd "$(dirname "$PYTHON_EXEC")" && pwd)/$(basename "$PYTHON_EXEC")"\n'
            "fi\n"
            'exec "$PYTHON_EXEC" "$@"\n'
        )
        bootstrap_script.chmod(0o755)

        # Try to start server with retry logic for port conflicts
        max_port_retries = 3
        last_error = None

        for port_attempt in range(max_port_retries):
            # Reserve a port - keeps socket bound to minimize race window
            reserved_socket, port = self._reserve_port()
            self._server_port = port
            auth_token_file, host_auth_token_path = self._prepare_server_auth()

            # Build singularity command
            # Note: --memory and --cpus flags are NOT used because they require cgroups
            # support (systemd running as init), which is typically not available on HPC
            # clusters. Resource limits should be enforced at the SLURM level instead
            # (via --mem, --cpus-per-task in sbatch/srun).
            # The default profile preserves the historical mounts. The explicit SciProbe
            # profile supplies a phase-specific set: hidden tests and the real verifier log
            # mount do not exist in the policy runtime, while verifier inputs are read-only.
            bind_mounts = self._runtime_bind_args()
            # --no-mount: default home,tmp,bind-paths so host $HOME is not mounted
            # (avoid altering host .bashrc/.bash_profile). Override via
            # harbor_environment_kwargs singularity_no_mount (use "" to allow all mounts).
            no_mount_args = self._runtime_no_mount_args()
            # Use exec + wrapper so /app exists before runtime chdir to image WORKDIR (R2E-Gym has no /app)
            bootstrap_cmd = [
                "bash",
                "-c",
                'exec /staging/bootstrap.sh "$@"',
                "bash",
                self._workdir,
                "/staging/_hbexec.py",
                "--port",
                str(self._server_port),
                "--workdir",
                self._workdir,
                "--auth-token-file",
                auth_token_file,
            ]
            cmd = [
                self._resolve_runtime_executable(),
                "exec",
                *self._runtime_environment_args(),
                *no_mount_args,
                "--pwd",
                self._workdir,
                "--writable-tmpfs",
                "--fakeroot",
                "--containall",
                "--pid",
                *bind_mounts,
                str(self._sif_path),
                *bootstrap_cmd,
            ]

            self.logger.info(
                f"Starting Singularity container with server on port {self._server_port} (attempt {port_attempt + 1}/{max_port_retries})"
            )

            # Release the reserved port and immediately start the container
            # The small window here is unavoidable, but SO_REUSEADDR helps
            reserved_socket.close()

            try:
                self._server_process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=self._runtime_subprocess_env(),
                )
            except Exception:
                self._discard_server_auth()
                raise

            # Start background task to stream server output
            self._stream_task = asyncio.create_task(self._stream_server_output())

            # Wait for server to be ready
            if self._server_auth_token is None:
                raise RuntimeError("Singularity server authentication was not prepared")
            self._http_client = httpx.AsyncClient(
                timeout=30.0,
                headers={"Authorization": f"Bearer {self._server_auth_token}"},
            )
            server_ready = False

            for i in range(60):  # 60 second timeout for server startup
                try:
                    response = await self._http_client.get(f"http://localhost:{self._server_port}/health")
                    if response.status_code == 200:
                        if host_auth_token_path.exists():
                            last_error = RuntimeError(
                                "Singularity server became ready without consuming its one-use authentication file"
                            )
                            self.logger.warning("Server authentication file still exists after authenticated health")
                            break
                        # IMPORTANT: Verify OUR server is still alive before declaring ready.
                        # Another concurrent trial may have grabbed this port and responded
                        # to our health check (Singularity shares host network namespace).
                        if self._server_process.returncode is not None:
                            await self._stream_task
                            last_error = RuntimeError(
                                f"Port collision on {self._server_port}: health check succeeded "
                                f"but our server process died. Another trial grabbed this port."
                            )
                            self.logger.warning(
                                f"Health check succeeded but server process died - "
                                f"port {self._server_port} collision with another trial"
                            )
                            break  # Will trigger retry with new port
                        self.logger.info("Singularity FastAPI server is ready")
                        self._server_auth_token_path = None
                        # Start memory watchdog now that server is ready
                        self._memory_watchdog_task = asyncio.create_task(self._memory_watchdog())
                        server_ready = True
                        break
                except httpx.RequestError:
                    pass

                # Check if process died (possibly due to port conflict)
                if self._server_process.returncode is not None:
                    await self._stream_task
                    last_error = RuntimeError(
                        f"Server process died on port {self._server_port}. Check trial.log for server output."
                    )
                    self.logger.warning(
                        f"Server failed to start on port {self._server_port}, will retry with new port"
                    )
                    break

                await asyncio.sleep(1)

            if server_ready:
                return

            # Clean up failed attempt before retry
            if self._http_client:
                await self._http_client.aclose()
                self._http_client = None
            await self._terminate_server_process()
            self._discard_server_auth()

        # All retries exhausted
        raise last_error or RuntimeError(
            f"Failed to start Singularity FastAPI server after {max_port_retries} port attempts"
        )

    async def _stream_server_output(self) -> None:
        """Stream server stdout/stderr to logger in real-time."""
        if not self._server_process or not self._server_process.stdout:
            return

        try:
            async for line in self._server_process.stdout:
                decoded = line.decode(errors="replace").rstrip()
                if decoded:
                    # Log at debug level to avoid cluttering trial logs
                    self.logger.debug(f"[server] {decoded}")
        except Exception as e:
            self.logger.debug(f"Server output stream ended: {e}")

    async def _terminate_server_process(self) -> None:
        """Terminate one command-server process without removing phase staging."""
        process = self._server_process
        if process and process.returncode is None:
            pid = process.pid
            try:
                process.terminate()
                self.logger.debug(f"Sent SIGTERM to Singularity process {pid}")
            except ProcessLookupError:
                self.logger.debug(f"Singularity process {pid} exited before SIGTERM")
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                self.logger.debug("Graceful shutdown timed out, force killing")
                try:
                    process.kill()
                except ProcessLookupError:
                    self.logger.debug(f"Singularity process {pid} exited before SIGKILL")
                await process.wait()
            try:
                subprocess.run(["pkill", "-9", "-P", str(pid)], capture_output=True, timeout=5)
            except Exception:
                pass

        if self._stream_task:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass
        self._stream_task = None
        self._server_process = None

    def _get_process_tree_memory(self, pid: int) -> int:
        """Get total PSS memory of a process and all its descendants.

        Uses PSS (Proportional Set Size) which properly accounts for shared memory
        by dividing it proportionally among sharing processes. Falls back to RSS
        if PSS is unavailable. Directly reads /proc for efficiency (no subprocess).
        Returns memory in bytes, or 0 if unable to read.

        Note: /proc reads are essentially instantaneous (kernel memory, not disk)
        so this doesn't need to be async.
        """

        def get_all_descendants(root_pid: int) -> set[int]:
            """Get all PIDs in the process tree by walking /proc children."""
            pids = set()
            to_visit = [root_pid]

            while to_visit:
                current = to_visit.pop()
                if current in pids:
                    continue
                pids.add(current)

                # Find children via /proc/[pid]/task/*/children
                try:
                    task_dir = Path(f"/proc/{current}/task")
                    for tid_dir in task_dir.iterdir():
                        children_file = tid_dir / "children"
                        try:
                            for child in children_file.read_text().split():
                                if child.isdigit():
                                    to_visit.append(int(child))
                        except (OSError, PermissionError):
                            pass
                except (OSError, PermissionError):
                    pass

            return pids

        def get_process_memory(p: int) -> int:
            """Get memory for a single process: PSS if available, else RSS."""
            # Try PSS from smaps_rollup (Linux 4.14+, more accurate)
            try:
                for line in Path(f"/proc/{p}/smaps_rollup").read_text().splitlines():
                    if line.startswith("Pss:"):
                        return int(line.split()[1]) * 1024
            except (OSError, PermissionError, ValueError, IndexError):
                pass

            # Fallback to RSS from statm (second field, in pages)
            try:
                rss_pages = int(Path(f"/proc/{p}/statm").read_text().split()[1])
                return rss_pages * os.sysconf("SC_PAGE_SIZE")
            except (OSError, PermissionError, ValueError, IndexError):
                pass

            return 0

        try:
            return sum(get_process_memory(p) for p in get_all_descendants(pid))
        except Exception:
            return 0

    async def _memory_watchdog(self) -> None:
        """Monitor memory usage and kill container if it exceeds the limit.

        This runs as a background task while the container is active.
        Features:
        - Adaptive intervals: checks every 1s when memory >50%, every 3s otherwise
        - Explosion detection: warns if memory growth rate would hit limit in <5s
        - Kill threshold at 95%: leaves headroom before actual OOM
        """
        # Configuration
        base_interval = 3  # seconds - normal check interval
        fast_interval = 1  # seconds - when memory is high
        warning_threshold = 0.5  # Switch to fast mode at 50%
        kill_threshold = 0.95  # Kill at 95% to leave headroom

        # State tracking
        last_mem_usage = 0
        last_check_time = 0.0

        self.logger.debug(
            f"Memory watchdog started: limit={self._memory_limit_bytes // 1024 // 1024}MB, "
            f"kill_at={kill_threshold * 100:.0f}%, intervals={fast_interval}s/{base_interval}s"
        )

        while True:
            try:
                # Check if server is still running
                if not self._server_process or self._server_process.returncode is not None:
                    self.logger.debug("Memory watchdog: server process ended, stopping watchdog")
                    break

                # Get memory usage of the entire process tree
                current_time = asyncio.get_event_loop().time()
                mem_usage = self._get_process_tree_memory(self._server_process.pid)
                mem_mb = mem_usage / 1024 / 1024
                limit_mb = self._memory_limit_bytes / 1024 / 1024
                usage_pct = mem_usage / self._memory_limit_bytes if self._memory_limit_bytes > 0 else 0

                # Calculate growth rate (bytes per second)
                if last_check_time > 0 and last_mem_usage > 0:
                    time_delta = current_time - last_check_time
                    if time_delta > 0:
                        growth_rate = (mem_usage - last_mem_usage) / time_delta
                        # Warn if growth rate would hit limit in less than 5 seconds
                        if growth_rate > 0:
                            remaining_bytes = self._memory_limit_bytes * kill_threshold - mem_usage
                            time_to_limit = remaining_bytes / growth_rate if growth_rate > 0 else float("inf")
                            if time_to_limit < 5 and time_to_limit > 0:
                                self.logger.warning(
                                    f"Memory explosion detected: {mem_mb:.0f}MB, "
                                    f"growing {growth_rate / 1024 / 1024:.0f}MB/s, "
                                    f"~{time_to_limit:.1f}s until limit"
                                )

                last_mem_usage = mem_usage
                last_check_time = current_time

                # Kill if exceeded threshold (95% to leave some headroom)
                if mem_usage > self._memory_limit_bytes * kill_threshold:
                    error_msg = f"Container exceeded memory limit ({mem_mb:.0f}MB > {limit_mb * kill_threshold:.0f}MB)"
                    self.logger.error(
                        f"Memory limit exceeded: {mem_mb:.0f}MB > {limit_mb * kill_threshold:.0f}MB ({usage_pct * 100:.0f}%). "
                        f"Killing container to prevent OOM."
                    )
                    # Set flag BEFORE killing so exec() can check it
                    self._memory_limit_exceeded = error_msg
                    # Kill the Singularity process - it will clean up internal processes
                    self._server_process.kill()
                    # Don't raise here - let exec() detect the error and raise properly
                    return

                # Adaptive interval: fast when memory is high
                if usage_pct > warning_threshold:
                    interval = fast_interval
                else:
                    interval = base_interval

                await asyncio.sleep(interval)

            except asyncio.CancelledError:
                self.logger.debug("Memory watchdog cancelled")
                raise
            except Exception as e:
                self.logger.debug(f"Memory watchdog error (continuing): {e}")
                await asyncio.sleep(base_interval)  # Sleep to prevent busy-loop on errors

    async def start(self, force_build: bool) -> None:
        """Start the Singularity environment."""
        if self._is_sif_image:
            self._sif_path = Path(self.task_env_config.docker_image)
        else:
            self._sif_path = await self._convert_docker_to_sif(self.task_env_config.docker_image)

        self._prepare_sciprobe_agent_runtime()

        # Start the FastAPI server
        await self._start_server()

    async def _stop_runtime(self) -> None:
        """Stop one phase runtime while preserving task-level isolation artifacts."""
        # Close HTTP client (don't send /shutdown - it could hit another trial's server
        # if there was a port collision; just terminate our process directly)
        if self._http_client:
            await self._http_client.aclose()
            self._http_client = None

        # Cancel memory watchdog first
        if self._memory_watchdog_task and not self._memory_watchdog_task.done():
            self._memory_watchdog_task.cancel()
            try:
                await self._memory_watchdog_task
            except asyncio.CancelledError:
                pass
        self._memory_watchdog_task = None

        # Terminate server process and its children. Singularity with --containall
        # should propagate signals to internal processes.
        await self._terminate_server_process()
        self._discard_server_auth()

        # Cleanup staging directory
        if self._staging_dir and self._staging_dir.exists():
            shutil.rmtree(self._staging_dir, ignore_errors=True)
        self._staging_dir = None
        self._server_port = None

    def _cleanup_sciprobe_isolation(self) -> None:
        """Close the held answer inode and remove all private phase artifacts."""
        if self._sciprobe_agent_answer_fd is not None:
            try:
                os.close(self._sciprobe_agent_answer_fd)
            except OSError:
                pass
            self._sciprobe_agent_answer_fd = None
        if self._sciprobe_isolation_dir and self._sciprobe_isolation_dir.exists():
            shutil.rmtree(self._sciprobe_isolation_dir, ignore_errors=True)
        self._sciprobe_isolation_dir = None
        self._sciprobe_agent_answer_path = None
        self._sciprobe_verifier_answer_path = None
        self._sciprobe_verifier_tests_dir = None
        self._sciprobe_agent_verifier_dir = None
        self._sciprobe_tests_source = None
        self._sciprobe_answer_sha256 = None
        self._sciprobe_answer_was_oversized = False
        self._runtime_phase = "agent"

    async def _activate_sciprobe_verifier(self, source: Path) -> None:
        """Replace the policy runtime with a clean verifier runtime.

        Harbor invokes ``upload_dir(task.tests, /tests)`` immediately before every
        verifier attempt. Intercepting that exact call keeps the integration pinned to
        Harbor's public environment contract and gives retries a new runtime too.
        """
        resolved_source = self._validate_sciprobe_tests_source(source)
        if self._sciprobe_tests_source is not None and resolved_source != self._sciprobe_tests_source:
            raise ValueError(
                f"SciProbe verifier retry changed tests source from {self._sciprobe_tests_source} to {resolved_source}"
            )

        # This wait is the security boundary: no answer or tests bytes are copied until
        # Singularity has torn down the policy PID namespace and its writable overlay.
        await self._stop_runtime()

        if self._sciprobe_verifier_answer_path is None:
            self._snapshot_sciprobe_answer()
        if self._sciprobe_verifier_tests_dir is None:
            self._snapshot_sciprobe_tests(resolved_source)

        self._runtime_phase = "verifier"
        self._reset_sciprobe_verifier_outputs()
        await self._start_server()

    async def stop(self, delete: bool) -> None:
        """Stop the Singularity environment and all child processes."""
        await self._stop_runtime()
        self._cleanup_sciprobe_isolation()

        # Note: We don't delete .sif files as they can be reused
        if delete:
            self.logger.debug(f"Singularity image preserved at {self._sif_path} for reuse")

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> ExecResult:
        """Execute a command in the Singularity container via HTTP."""
        if not self._http_client or not self._server_port:
            raise RuntimeError("Singularity environment not started")

        # Check if memory watchdog already killed the container
        if self._memory_limit_exceeded:
            raise MemoryLimitExceededError(self._memory_limit_exceeded)

        try:
            # Calculate HTTP timeout:
            # - If timeout_sec provided: add 10s buffer for HTTP overhead
            # - If timeout_sec is None: use a generous default (600s) to prevent
            #   infinite hangs when the container dies (e.g. OOM-killed).
            _DEFAULT_HTTP_TIMEOUT = 600
            http_timeout = (timeout_sec + 10) if timeout_sec else _DEFAULT_HTTP_TIMEOUT

            response = await self._http_client.post(
                f"http://localhost:{self._server_port}/exec",
                json={
                    "command": command,
                    "cwd": cwd,
                    "env": env,
                    "timeout_sec": timeout_sec,
                },
                timeout=http_timeout,
            )
            response.raise_for_status()
            result = response.json()

            exec_result = ExecResult(
                stdout=result.get("stdout"),
                stderr=result.get("stderr"),
                return_code=result.get("return_code", 1),
            )

            # Log errors so they're visible in trial logs (stderr is otherwise discarded)
            if exec_result.return_code != 0:
                error_output = exec_result.stderr or exec_result.stdout or "<no output>"
                self.logger.warning(f"Command failed (rc={exec_result.return_code}): {error_output}")

            return exec_result

        except httpx.TimeoutException:
            # Check if memory watchdog killed the container during request
            if self._memory_limit_exceeded:
                raise MemoryLimitExceededError(self._memory_limit_exceeded)
            raise asyncio.TimeoutError(
                f"HTTP request timed out after {http_timeout} seconds" if http_timeout else "HTTP request timed out"
            )
        except (httpx.ConnectError, httpx.RemoteProtocolError):
            # Check if memory watchdog killed the container
            if self._memory_limit_exceeded:
                raise MemoryLimitExceededError(self._memory_limit_exceeded)
            raise  # Re-raise original error if not memory-related

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        """Upload a file to the container via staging directory."""
        source = Path(source_path)
        if not source.exists():
            raise FileNotFoundError(f"Source file not found: {source}")

        # Copy to staging
        staging_file = self._staging_dir / source.name
        shutil.copy2(source, staging_file)

        # Move to target in container
        result = await self.exec(f"cp /staging/{source.name} {target_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to upload file: {error_output}")

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        """Upload a directory to the container via staging directory."""
        source = Path(source_dir)
        if not source.exists():
            raise FileNotFoundError(f"Source directory not found: {source}")

        if (
            self._uses_sciprobe_verifier_isolation
            and target_dir.startswith("/")
            and posixpath.normpath(target_dir) == str(EnvironmentPaths.tests_dir)
        ):
            await self._activate_sciprobe_verifier(source)
            return

        # Copy to staging
        staging_subdir = self._staging_dir / source.name
        if staging_subdir.exists():
            shutil.rmtree(staging_subdir)
        shutil.copytree(source, staging_subdir)

        # Create target directory and copy
        await self.exec(f"mkdir -p {target_dir}")
        result = await self.exec(f"cp -r /staging/{source.name}/* {target_dir}/")
        if result.return_code != 0:
            # Try alternative approach
            result = await self.exec(f"cp -r /staging/{source.name} {target_dir}")
            if result.return_code != 0:
                error_output = result.stderr or result.stdout or "<no output>"
                raise RuntimeError(f"Failed to upload directory: {error_output}")

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        """Download a file from the container via staging directory."""
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Copy to staging in container
        filename = Path(source_path).name
        staging_path = f"/staging/download_{filename}"
        result = await self.exec(f"cp {source_path} {staging_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to download file: {error_output}")

        # Copy from staging to target
        staging_file = self._staging_dir / f"download_{filename}"
        if staging_file.exists():
            shutil.copy2(staging_file, target)
            staging_file.unlink()
        else:
            raise RuntimeError(f"File not found in staging: {staging_file}")

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        """Download a directory from the container via staging directory."""
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)

        # Copy to staging in container
        dirname = Path(source_dir).name
        staging_path = f"/staging/download_{dirname}"
        result = await self.exec(f"cp -r {source_dir} {staging_path}")
        if result.return_code != 0:
            error_output = result.stderr or result.stdout or "<no output>"
            raise RuntimeError(f"Failed to download directory: {error_output}")

        # Copy from staging to target
        staging_subdir = self._staging_dir / f"download_{dirname}"
        if staging_subdir.exists():
            # Copy contents
            for item in staging_subdir.iterdir():
                dest = target / item.name
                if item.is_dir():
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
            shutil.rmtree(staging_subdir)
        else:
            raise RuntimeError(f"Directory not found in staging: {staging_subdir}")
