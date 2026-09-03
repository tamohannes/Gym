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
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from nemo_gym.base_resources_server import BaseRunRequest
from nemo_gym.base_responses_api_agent import (
    BaseResponsesAPIAgent,
    BaseResponsesAPIAgentConfig,
    SimpleResponsesAPIAgent,
)
from nemo_gym.server_utils import ServerClient


class TestBaseResponsesAPIAgent:
    def test_BaseResponsesAPIAgent(self) -> None:
        config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="")
        BaseResponsesAPIAgent(config=config)

    def test_SimpleResponsesAPIAgent(self) -> None:
        config = BaseResponsesAPIAgentConfig(host="", port=0, entrypoint="", name="")

        class TestSimpleResponsesAPIAgent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

            async def run(self, body=...):
                raise NotImplementedError

        agent = TestSimpleResponsesAPIAgent(config=config, server_client=MagicMock(spec=ServerClient))
        agent.setup_webserver()

    def test_trusted_ingress_rejects_untrusted_calls_before_agent_handlers(self, monkeypatch) -> None:
        token = "trusted-orchestrator-token-0123456789"
        monkeypatch.setenv("TEST_TRUSTED_INGRESS_TOKEN", token)
        config = BaseResponsesAPIAgentConfig(
            host="",
            port=0,
            entrypoint="",
            name="protected-agent",
            trusted_ingress_token_env_var="TEST_TRUSTED_INGRESS_TOKEN",
            trusted_ingress_header_name="X-Test-Trusted-Ingress",
        )
        run_calls = []

        class ProtectedAgent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

            async def run(self, body: BaseRunRequest):
                run_calls.append(body)
                return {"ok": True}

        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {"observability_enabled": False}
        agent = ProtectedAgent(config=config, server_client=server_client)
        client = TestClient(agent.setup_webserver())
        payload = {"responses_create_params": {"input": "question"}}

        protected_calls = (
            ("/run", payload),
            ("/v1/responses", payload["responses_create_params"]),
            ("/ng-rollout/0-0-0/v1/responses", payload["responses_create_params"]),
            ("/ng-rollout/0-0-0/run", payload),
            ("/rollout/0-0-0/run", payload),
            ("/aggregate_metrics", {"verify_responses": []}),
        )
        for path, body in protected_calls:
            assert client.post(path, json=body).status_code == 403
            assert (
                client.post(
                    path,
                    json=body,
                    headers={"X-Test-Trusted-Ingress": "wrong"},
                ).status_code
                == 403
            )
        assert run_calls == []

        response = client.post(
            "/run",
            json=payload,
            headers={"X-Test-Trusted-Ingress": token},
        )
        assert response.status_code == 200
        assert response.json() == {"ok": True}
        assert token not in response.text
        assert len(run_calls) == 1

    def test_trusted_ingress_fails_closed_at_startup_when_secret_is_unavailable(self, monkeypatch) -> None:
        monkeypatch.delenv("TEST_TRUSTED_INGRESS_TOKEN", raising=False)
        config = BaseResponsesAPIAgentConfig(
            host="",
            port=0,
            entrypoint="",
            name="protected-agent",
            trusted_ingress_token_env_var="TEST_TRUSTED_INGRESS_TOKEN",
            trusted_ingress_header_name="X-Test-Trusted-Ingress",
        )
        run_calls = []

        class ProtectedAgent(SimpleResponsesAPIAgent):
            async def responses(self, body=...):
                raise NotImplementedError

            async def run(self, body: BaseRunRequest):
                run_calls.append(body)
                return {"ok": True}

        server_client = MagicMock(spec=ServerClient)
        server_client.global_config_dict = {"observability_enabled": False}
        agent = ProtectedAgent(config=config, server_client=server_client)
        import pytest

        with pytest.raises(RuntimeError, match="trusted ingress authentication is unavailable"):
            agent.setup_webserver()
        assert run_calls == []
