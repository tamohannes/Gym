# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import asyncio
import hashlib
import stat
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from harbor.environments.base import ExecResult
from harbor.models.task.config import EnvironmentConfig as TaskEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import (
    SCIPROBE_VERIFIER_ISOLATION_PROFILE,
    SingularityEnvironment,
)


@pytest.fixture
def make_environment(tmp_path):
    environments = []

    def _make(
        *,
        profile=SCIPROBE_VERIFIER_ISOLATION_PROFILE,
        marker=True,
        metadata_source="sciprobe",
        answer_max_bytes=1024 * 1024,
        unexpected_env_file=False,
        data_symlink_target=None,
    ):
        task_root = tmp_path / f"task-{len(environments)}"
        env_files = task_root / "environment" / "files"
        env_files.mkdir(parents=True)
        (env_files / "setup.sh").write_text("#!/bin/sh\nmkdir -p /app/data\n", encoding="utf-8")
        (env_files / "data").mkdir()
        (env_files / "data" / "input.json").write_text('{"x": 1}\n', encoding="utf-8")
        if unexpected_env_file:
            (env_files / "private-checks.py").write_text("# must stay hidden\n", encoding="utf-8")
        if data_symlink_target is not None:
            (env_files / "data" / "linked-input.json").symlink_to(data_symlink_target)
        tests_dir = task_root / "tests"
        tests_dir.mkdir()
        (tests_dir / "test.sh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (tests_dir / "checks.py").write_text("# hidden\n", encoding="utf-8")
        if marker:
            (task_root / ".sciprobe-harbor-task").write_text("exported\n", encoding="utf-8")
        (task_root / "task.toml").write_text(
            f'version = "1.0"\n\n[metadata]\nsource = "{metadata_source}"\n',
            encoding="utf-8",
        )
        trial_paths = TrialPaths(trial_dir=tmp_path / f"trial-{len(environments)}")
        environment = SingularityEnvironment(
            environment_dir=task_root / "environment",
            environment_name=task_root.name,
            session_id=f"{task_root.name}__trial-1",
            trial_paths=trial_paths,
            task_env_config=TaskEnvironmentConfig(
                docker_image="example/sciprobe:1",
                cpus=1,
                memory_mb=2048,
                storage_mb=10240,
                gpus=0,
                allow_internet=True,
            ),
            verifier_isolation_profile=profile,
            sciprobe_answer_max_bytes=answer_max_bytes,
        )
        environments.append(environment)
        return environment

    yield _make

    for environment in environments:
        environment._cleanup_sciprobe_isolation()


def _prepare_with_staging(environment: SingularityEnvironment, tmp_path: Path, name: str = "staging") -> None:
    environment._prepare_sciprobe_agent_runtime()
    environment._staging_dir = tmp_path / name
    environment._staging_dir.mkdir()


def _mounts_by_target(environment: SingularityEnvironment):
    return {target: (source, read_only) for source, target, read_only in environment._runtime_bind_specs()}


class TestSciProbeProfileValidation:
    def test_profile_is_opt_in(self, make_environment):
        environment = make_environment(profile=None, marker=False, metadata_source="another-source")
        assert environment._uses_sciprobe_verifier_isolation is False

    def test_rejects_unknown_profile(self, make_environment):
        with pytest.raises(ValueError, match="Unsupported verifier_isolation_profile"):
            make_environment(profile="answer-json-v2")

    def test_requires_exporter_marker(self, make_environment):
        with pytest.raises(ValueError, match="owner marker"):
            make_environment(marker=False)

    def test_requires_sciprobe_metadata_source(self, make_environment):
        with pytest.raises(ValueError, match=r'metadata\]\.source = "sciprobe"'):
            make_environment(metadata_source="not-sciprobe")

    def test_rejects_unexpected_policy_visible_environment_file(self, make_environment):
        with pytest.raises(ValueError, match="only permits setup.sh and data"):
            make_environment(unexpected_env_file=True)

    def test_rejects_symlink_in_policy_visible_data(self, make_environment, tmp_path):
        outside = tmp_path / "outside-input.json"
        outside.write_text('{"secret": true}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="refuses symlink"):
            make_environment(data_symlink_target=outside)

    @pytest.mark.parametrize("answer_max_bytes", [0, -1, True, 1.5, "10"])
    def test_requires_positive_integer_answer_limit(self, make_environment, answer_max_bytes):
        with pytest.raises(ValueError, match="positive integer"):
            make_environment(answer_max_bytes=answer_max_bytes)


class TestSciProbePhaseMounts:
    @pytest.mark.parametrize(
        ("available", "expected"),
        [
            (
                {"singularity": "/usr/local/bin/singularity", "apptainer": "/usr/local/bin/apptainer"},
                "/usr/local/bin/singularity",
            ),
            ({"apptainer": "/usr/local/bin/apptainer"}, "/usr/local/bin/apptainer"),
        ],
    )
    def test_runtime_selection_prefers_singularity_then_apptainer(
        self, make_environment, monkeypatch, available, expected
    ):
        environment = make_environment()
        monkeypatch.setattr(
            "responses_api_agents.harbor_agent.custom_envs.singularity.singularity.shutil.which",
            lambda candidate: available.get(candidate),
        )

        assert environment._resolve_runtime_executable() == expected

    def test_agent_phase_hides_tests_and_real_verifier_outputs(self, make_environment, tmp_path):
        environment = make_environment()
        _prepare_with_staging(environment, tmp_path)

        mounts = _mounts_by_target(environment)
        assert "/tests" not in mounts
        assert mounts["/app/answer.json"] == (environment._sciprobe_agent_answer_path, False)
        assert mounts["/logs/agent"] == (environment.trial_paths.agent_dir, False)
        assert mounts["/logs/verifier"] == (environment._sciprobe_agent_verifier_dir, False)
        assert mounts["/logs/verifier"][0] != environment.trial_paths.verifier_dir
        assert mounts["/staging/env_files"] == (environment.environment_dir / "files", True)

    def test_verifier_phase_has_only_read_only_answer_and_tests(self, make_environment, tmp_path):
        environment = make_environment()
        _prepare_with_staging(environment, tmp_path)
        environment._snapshot_sciprobe_answer()
        environment._snapshot_sciprobe_tests(environment._sciprobe_task_root / "tests")
        environment._runtime_phase = "verifier"

        mounts = _mounts_by_target(environment)
        assert "/logs/agent" not in mounts
        assert mounts["/app/answer.json"] == (environment._sciprobe_verifier_answer_path, True)
        assert mounts["/tests"] == (environment._sciprobe_verifier_tests_dir, True)
        assert mounts["/logs/verifier"] == (environment.trial_paths.verifier_dir, False)
        assert mounts["/staging/env_files"] == (environment.environment_dir / "files", True)

        bind_args = environment._runtime_bind_args()
        assert f"{environment._sciprobe_verifier_answer_path}:/app/answer.json:ro" in bind_args
        assert f"{environment._sciprobe_verifier_tests_dir}:/tests:ro" in bind_args

    def test_default_profile_preserves_historical_writable_mounts(self, make_environment, tmp_path):
        environment = make_environment(profile=None)
        environment.trial_paths.mkdir()
        environment._staging_dir = tmp_path / "default-staging"
        environment._staging_dir.mkdir()

        mounts = _mounts_by_target(environment)
        assert mounts["/logs/agent"] == (environment.trial_paths.agent_dir, False)
        assert mounts["/logs/verifier"] == (environment.trial_paths.verifier_dir, False)
        assert mounts["/staging/env_files"] == (environment.environment_dir / "files", False)
        assert "/app/answer.json" not in mounts
        assert "/tests" not in mounts

    def test_profile_enforces_no_automatic_host_mounts(self, make_environment):
        environment = make_environment()
        environment._singularity_no_mount = ""

        args = environment._runtime_no_mount_args()
        disabled = {args[index + 1] for index, value in enumerate(args) if value == "--no-mount"}

        assert {"home", "tmp", "cwd", "hostfs", "bind-paths"} <= disabled

    def test_profile_strips_environment_driven_binds_and_overlays(self, make_environment, monkeypatch):
        environment = make_environment()
        monkeypatch.setenv("SINGULARITY_BIND", "/host:/escape")
        monkeypatch.setenv("APPTAINER_MOUNT", "type=bind,src=/host,dst=/escape")
        monkeypatch.setenv("SINGULARITY_OVERLAY", "/host/persistent.img")
        monkeypatch.setenv("APPTAINERENV_BASH_ENV", "/host/injected.sh")
        monkeypatch.setenv("SINGULARITYENV_LD_PRELOAD", "/host/injected.so")
        monkeypatch.setenv("SAFE_RUNTIME_SETTING", "kept")

        runtime_environment = environment._runtime_subprocess_env()

        assert "SINGULARITY_BIND" not in runtime_environment
        assert "APPTAINER_MOUNT" not in runtime_environment
        assert "SINGULARITY_OVERLAY" not in runtime_environment
        assert "APPTAINERENV_BASH_ENV" not in runtime_environment
        assert "SINGULARITYENV_LD_PRELOAD" not in runtime_environment
        assert runtime_environment["SAFE_RUNTIME_SETTING"] == "kept"

    def test_default_profile_inherits_runtime_environment(self, make_environment):
        environment = make_environment(profile=None)
        assert environment._runtime_subprocess_env() is None

    def test_profile_clears_trusted_process_environment(self, make_environment):
        environment = make_environment()
        assert environment._runtime_environment_args() == ["--cleanenv"]

    def test_default_profile_preserves_historical_environment_behavior(self, make_environment):
        environment = make_environment(profile=None)
        assert environment._runtime_environment_args() == []

    @pytest.mark.asyncio
    async def test_start_server_keeps_token_out_of_argv_env_and_staging_after_readiness(
        self, make_environment, monkeypatch
    ):
        environment = make_environment()
        environment._prepare_sciprobe_agent_runtime()
        environment._sif_path = Path("/tmp/example.sif")
        spawned = {}

        class FakeProcess:
            def __init__(self):
                self.returncode = None
                self.pid = 12345
                self.stdout = None

            def terminate(self):
                self.returncode = 0

            def kill(self):
                self.returncode = -9

            async def wait(self):
                return self.returncode

        class FakeResponse:
            def __init__(self, status_code):
                self.status_code = status_code

        class FakeClient:
            def __init__(self, *, timeout, headers):
                self.headers = headers
                self.health_calls = 0
                spawned["client"] = self

            async def get(self, url):
                self.health_calls += 1
                if self.health_calls == 1:
                    return FakeResponse(401)
                token_files = list(environment._staging_dir.glob(".hb-auth-*"))
                assert len(token_files) == 1
                from responses_api_agents.harbor_agent.custom_envs.singularity.server import (
                    _read_and_remove_auth_token,
                )

                assert _read_and_remove_auth_token(str(token_files[0])) == self.headers["Authorization"].removeprefix(
                    "Bearer "
                )
                return FakeResponse(200)

            async def aclose(self):
                pass

        async def create_process(*args, **kwargs):
            spawned["argv"] = args
            spawned["env"] = kwargs["env"]
            return FakeProcess()

        monkeypatch.setattr(environment, "_resolve_runtime_executable", lambda: "/usr/local/bin/singularity")
        monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)
        monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
        monkeypatch.setattr(environment, "_stream_server_output", AsyncMock())
        monkeypatch.setattr(environment, "_memory_watchdog", AsyncMock())
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        monkeypatch.setattr(
            "responses_api_agents.harbor_agent.custom_envs.singularity.singularity.subprocess.run",
            Mock(),
        )

        await environment._start_server()

        token = spawned["client"].headers["Authorization"].removeprefix("Bearer ")
        assert spawned["client"].health_calls == 2
        assert spawned["argv"].count("--auth-token-file") == 1
        assert token not in "\0".join(str(argument) for argument in spawned["argv"])
        assert token not in repr(spawned["env"])
        assert not list(environment._staging_dir.glob(".hb-auth-*"))
        assert environment._server_auth_token_path is None

        await environment._stop_runtime()


class TestSciProbeVerifierTransition:
    @pytest.mark.asyncio
    async def test_tests_upload_replaces_policy_runtime_and_snapshots_one_file(
        self, make_environment, tmp_path, monkeypatch
    ):
        environment = make_environment()
        environment._prepare_sciprobe_agent_runtime()
        answer = b'{"result": 42}\n'
        environment._sciprobe_agent_answer_path.write_bytes(answer)

        outside = tmp_path / "outside.txt"
        outside.write_text("keep", encoding="utf-8")
        verifier_dir = environment.trial_paths.verifier_dir
        (verifier_dir / "reward.txt").write_text("1", encoding="utf-8")
        (verifier_dir / "planted-link").symlink_to(outside)
        (verifier_dir / "nested").mkdir()
        (verifier_dir / "nested" / "old.txt").write_text("old", encoding="utf-8")

        events = []

        async def stop_runtime():
            events.append("stop")
            assert environment._sciprobe_verifier_answer_path is None

        async def start_server():
            events.append("start")

        monkeypatch.setattr(environment, "_stop_runtime", stop_runtime)
        monkeypatch.setattr(environment, "_start_server", start_server)

        await environment.upload_dir(environment._sciprobe_task_root / "tests", "/tests/")

        assert events == ["stop", "start"]
        assert environment._runtime_phase == "verifier"
        assert environment._sciprobe_verifier_answer_path.read_bytes() == answer
        assert environment._sciprobe_verifier_answer_path.stat().st_ino != (
            environment._sciprobe_agent_answer_path.stat().st_ino
        )
        assert stat.S_IMODE(environment._sciprobe_verifier_answer_path.stat().st_mode) == 0o400
        assert environment._sciprobe_answer_sha256 == hashlib.sha256(answer).hexdigest()
        assert (environment._sciprobe_verifier_tests_dir / "checks.py").read_text() == "# hidden\n"
        assert list(verifier_dir.iterdir()) == []
        assert outside.read_text(encoding="utf-8") == "keep"

    @pytest.mark.asyncio
    async def test_retry_gets_fresh_runtime_but_reuses_immutable_snapshots(self, make_environment, monkeypatch):
        environment = make_environment()
        environment._prepare_sciprobe_agent_runtime()
        environment._sciprobe_agent_answer_path.write_bytes(b'{"first": true}')
        events = []

        async def stop_runtime():
            events.append("stop")

        async def start_server():
            events.append("start")

        monkeypatch.setattr(environment, "_stop_runtime", stop_runtime)
        monkeypatch.setattr(environment, "_start_server", start_server)
        tests_source = environment._sciprobe_task_root / "tests"

        await environment.upload_dir(tests_source, "/tests")
        answer_snapshot = environment._sciprobe_verifier_answer_path
        tests_snapshot = environment._sciprobe_verifier_tests_dir
        answer_inode = answer_snapshot.stat().st_ino
        tests_text = (tests_snapshot / "test.sh").read_text(encoding="utf-8")

        environment._sciprobe_agent_answer_path.write_bytes(b'{"second": true}')
        (tests_source / "test.sh").write_text("#!/bin/sh\nexit 99\n", encoding="utf-8")
        (environment.trial_paths.verifier_dir / "reward.json").write_text('{"reward": 1}')
        await environment.upload_dir(tests_source, "/tests")

        assert events == ["stop", "start", "stop", "start"]
        assert environment._sciprobe_verifier_answer_path == answer_snapshot
        assert answer_snapshot.stat().st_ino == answer_inode
        assert answer_snapshot.read_bytes() == b'{"first": true}'
        assert environment._sciprobe_verifier_tests_dir == tests_snapshot
        assert (tests_snapshot / "test.sh").read_text(encoding="utf-8") == tests_text
        assert list(environment.trial_paths.verifier_dir.iterdir()) == []

    @pytest.mark.asyncio
    async def test_runtime_start_failure_leaves_no_reward(self, make_environment, monkeypatch):
        environment = make_environment()
        environment._prepare_sciprobe_agent_runtime()
        (environment.trial_paths.verifier_dir / "reward.txt").write_text("1")
        monkeypatch.setattr(environment, "_stop_runtime", AsyncMock())
        monkeypatch.setattr(
            environment,
            "_start_server",
            AsyncMock(side_effect=RuntimeError("verifier container failed")),
        )

        with pytest.raises(RuntimeError, match="verifier container failed"):
            await environment.upload_dir(environment._sciprobe_task_root / "tests", "/tests")

        assert list(environment.trial_paths.verifier_dir.iterdir()) == []

    @pytest.mark.asyncio
    async def test_symlinked_hidden_test_is_rejected_before_policy_runtime_stops(
        self, make_environment, tmp_path, monkeypatch
    ):
        environment = make_environment()
        environment._prepare_sciprobe_agent_runtime()
        outside = tmp_path / "secret.py"
        outside.write_text("SECRET = 1\n")
        (environment._sciprobe_task_root / "tests" / "leak.py").symlink_to(outside)
        stop_runtime = AsyncMock()
        monkeypatch.setattr(environment, "_stop_runtime", stop_runtime)

        with pytest.raises(ValueError, match="refuses symlink"):
            await environment.upload_dir(environment._sciprobe_task_root / "tests", "/tests")

        stop_runtime.assert_not_awaited()
        assert list(environment.trial_paths.verifier_dir.iterdir()) == []


class TestSciProbeAnswerSnapshot:
    @pytest.mark.parametrize("payload", [b"", b"{not-json", b"\xff\xfe"])
    def test_empty_malformed_and_non_utf8_answers_cross_unchanged(self, make_environment, payload):
        environment = make_environment()
        environment._prepare_sciprobe_agent_runtime()
        environment._sciprobe_agent_answer_path.write_bytes(payload)

        environment._snapshot_sciprobe_answer()

        assert environment._sciprobe_verifier_answer_path.read_bytes() == payload
        assert environment._sciprobe_answer_was_oversized is False

    def test_oversized_answer_becomes_empty_policy_submission(self, make_environment):
        environment = make_environment(answer_max_bytes=4)
        environment._prepare_sciprobe_agent_runtime()
        environment._sciprobe_agent_answer_path.write_bytes(b"12345")

        environment._snapshot_sciprobe_answer()

        assert environment._sciprobe_verifier_answer_path.read_bytes() == b""
        assert environment._sciprobe_answer_sha256 == hashlib.sha256(b"").hexdigest()
        assert environment._sciprobe_answer_was_oversized is True

    def test_snapshot_reads_preopened_inode_not_replacement_path(self, make_environment):
        environment = make_environment()
        environment._prepare_sciprobe_agent_runtime()
        answer_path = environment._sciprobe_agent_answer_path
        answer_path.write_bytes(b"held-inode")
        answer_path.unlink()
        answer_path.write_bytes(b"replacement-path")

        environment._snapshot_sciprobe_answer()

        assert environment._sciprobe_verifier_answer_path.read_bytes() == b"held-inode"


class TestCancellationCleanup:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("race_signal", ["terminate", "kill"])
    async def test_server_process_exit_races_are_tolerated(self, make_environment, monkeypatch, race_signal):
        environment = make_environment()

        class ExitedServerProcess:
            def __init__(self):
                self.returncode = None
                self.pid = 12345
                self.wait_calls = 0

            def terminate(self):
                if race_signal == "terminate":
                    self.returncode = 0
                    raise ProcessLookupError

            def kill(self):
                if race_signal == "kill":
                    self.returncode = 0
                    raise ProcessLookupError

            async def wait(self):
                self.wait_calls += 1
                return self.returncode

        process = ExitedServerProcess()
        environment._server_process = process

        if race_signal == "kill":
            wait_calls = 0

            async def timeout_once(awaitable, *, timeout):
                nonlocal wait_calls
                assert timeout == 5.0
                wait_calls += 1
                if wait_calls == 1:
                    awaitable.close()
                    raise asyncio.TimeoutError
                return await awaitable

            monkeypatch.setattr(asyncio, "wait_for", timeout_once)
        monkeypatch.setattr(
            "responses_api_agents.harbor_agent.custom_envs.singularity.singularity.subprocess.run",
            Mock(),
        )

        await environment._terminate_server_process()

        assert environment._server_process is None
        assert process.wait_calls >= 1

    @pytest.mark.asyncio
    async def test_canceled_image_pull_is_reaped_and_partial_sif_removed(
        self, make_environment, tmp_path, monkeypatch
    ):
        environment = make_environment()
        environment._image_cache_dir = tmp_path / "sif-cache"
        started = asyncio.Event()

        class FakePullProcess:
            def __init__(self, partial_path):
                self.partial_path = partial_path
                self.returncode = None
                self.terminated = False

            async def communicate(self):
                self.partial_path.write_bytes(b"partial-sif")
                started.set()
                await asyncio.Event().wait()

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def kill(self):
                self.returncode = -9

            async def wait(self):
                return self.returncode

        spawned = {}

        async def create_process(*args, **_kwargs):
            process = FakePullProcess(Path(args[2]))
            spawned["process"] = process
            return process

        monkeypatch.setattr(environment, "_resolve_runtime_executable", lambda: "/usr/local/bin/singularity")
        monkeypatch.setattr(asyncio, "create_subprocess_exec", create_process)

        conversion = asyncio.create_task(environment._convert_docker_to_sif("example/sciprobe:1"))
        await started.wait()
        partial_path = spawned["process"].partial_path
        conversion.cancel()
        with pytest.raises(asyncio.CancelledError):
            await conversion

        assert spawned["process"].terminated is True
        assert not partial_path.exists()

    @pytest.mark.asyncio
    async def test_pull_reaper_escalates_to_kill(self, monkeypatch):
        class HungPullProcess:
            def __init__(self):
                self.returncode = None
                self.terminated = False
                self.killed = False

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True
                self.returncode = -9

            async def wait(self):
                if self.returncode is None:
                    await asyncio.Event().wait()
                return self.returncode

        async def immediate_timeout(awaitable, *, timeout):
            assert timeout == 3.0
            awaitable.close()
            raise asyncio.TimeoutError

        process = HungPullProcess()
        monkeypatch.setattr(asyncio, "wait_for", immediate_timeout)

        await SingularityEnvironment._terminate_pull_process(process)

        assert process.terminated is True
        assert process.killed is True

    @pytest.mark.asyncio
    async def test_canceled_server_start_cleans_process_token_and_staging(
        self, make_environment, tmp_path, monkeypatch
    ):
        environment = make_environment()
        started = asyncio.Event()

        class FakeServerProcess:
            def __init__(self):
                self.returncode = None
                self.pid = 12345
                self.terminated = False

            def terminate(self):
                self.terminated = True
                self.returncode = -15

            def kill(self):
                self.returncode = -9

            async def wait(self):
                return self.returncode

        process = FakeServerProcess()

        async def partial_start():
            environment._staging_dir = tmp_path / "partial-staging"
            environment._staging_dir.mkdir()
            environment._prepare_server_auth()
            environment._server_process = process
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(environment, "_start_server_impl", partial_start)
        monkeypatch.setattr(
            "responses_api_agents.harbor_agent.custom_envs.singularity.singularity.subprocess.run",
            Mock(),
        )

        startup = asyncio.create_task(environment._start_server())
        await started.wait()
        token_path = environment._server_auth_token_path
        startup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await startup

        assert process.terminated is True
        assert token_path is not None and not token_path.exists()
        assert environment._server_auth_token is None
        assert environment._staging_dir is None


@pytest.mark.asyncio
async def test_default_profile_uploads_tests_without_phase_transition(make_environment, tmp_path, monkeypatch):
    environment = make_environment(profile=None)
    environment._staging_dir = tmp_path / "default-upload-staging"
    environment._staging_dir.mkdir()
    transition = AsyncMock()
    monkeypatch.setattr(environment, "_activate_sciprobe_verifier", transition)
    monkeypatch.setattr(environment, "exec", AsyncMock(return_value=ExecResult(stdout="", stderr="", return_code=0)))

    await environment.upload_dir(environment.environment_dir.parent / "tests", "/tests")

    transition.assert_not_awaited()
    assert (environment._staging_dir / "tests" / "test.sh").is_file()
    assert environment.exec.await_count == 2
