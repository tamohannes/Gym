# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient

from responses_api_agents.harbor_agent.custom_envs.singularity import server


def _authorization(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_server_rejects_missing_bearer_on_every_route(monkeypatch) -> None:
    server.app.state.auth_token = "runtime-b-token-with-at-least-32-bytes"
    popen = Mock()
    monkeypatch.setattr(server.subprocess, "Popen", popen)
    monkeypatch.setattr(server.shutil, "which", lambda _command: None)

    with TestClient(server.app) as client:
        assert client.get("/health").status_code == 401
        assert client.post("/exec", json={"command": "true"}).status_code == 401

    popen.assert_not_called()


def test_token_from_runtime_a_cannot_execute_on_runtime_b(monkeypatch) -> None:
    token_a = "runtime-a-token-with-at-least-32-bytes"
    token_b = "runtime-b-token-with-at-least-32-bytes"
    server.app.state.auth_token = token_b
    process = Mock(returncode=0)
    process.communicate.return_value = ("runtime-b", None)
    popen = Mock(return_value=process)
    monkeypatch.setattr(server.subprocess, "Popen", popen)
    monkeypatch.setattr(server.shutil, "which", lambda _command: None)

    with TestClient(server.app) as client:
        rejected = client.post("/exec", headers=_authorization(token_a), json={"command": "true"})
        accepted = client.post("/exec", headers=_authorization(token_b), json={"command": "true"})

    assert rejected.status_code == 401
    assert accepted.status_code == 200
    assert accepted.json() == {"stdout": "runtime-b", "stderr": None, "return_code": 0}
    popen.assert_called_once()


def test_auth_token_file_is_closed_and_removed_before_serving(tmp_path) -> None:
    token = "one-use-runtime-token-with-at-least-32-bytes"
    token_path = tmp_path / ".hb-auth-token"
    token_path.write_text(token, encoding="ascii")

    loaded = server._read_and_remove_auth_token(str(token_path))

    assert loaded == token
    assert not token_path.exists()
    proc_fd = Path("/proc/self/fd")
    if proc_fd.is_dir():
        open_targets = []
        for fd_path in proc_fd.iterdir():
            try:
                open_targets.append(fd_path.resolve(strict=True))
            except FileNotFoundError:
                pass
        assert token_path not in open_targets
