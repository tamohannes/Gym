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
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from nemo_gym import openai_utils
from nemo_gym.openai_utils import (
    RETRY_MAX_TRIES,
    NeMoGymAsyncOpenAI,
    NeMoGymResponseCreateParamsNonStreaming,
    _next_backoff,
    _parse_retry_after,
)


def _mock_response(status: int, content: bytes = b"err", retry_after: str | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.headers = {"Retry-After": retry_after} if retry_after is not None else {}
    resp.content.read = AsyncMock(return_value=content)
    return resp


class TestOpenAIUtils:
    async def test_NeMoGymAsyncOpenAI(self) -> None:
        NeMoGymAsyncOpenAI(api_key="abc", base_url="https://api.openai.com/v1")

    def test_parse_retry_after(self) -> None:
        assert _parse_retry_after(None) is None
        assert _parse_retry_after("") is None
        assert _parse_retry_after("not-a-number") is None
        assert _parse_retry_after("-1") is None
        assert _parse_retry_after("5") == 5.0
        assert _parse_retry_after(" 3 ") == 3.0
        # Capped to RETRY_MAX_RETRY_AFTER_SECONDS
        from nemo_gym.openai_utils import RETRY_MAX_RETRY_AFTER_SECONDS

        assert _parse_retry_after("99999") == RETRY_MAX_RETRY_AFTER_SECONDS

    def test_next_backoff_schedule(self) -> None:
        # Schedule: INITIAL=5, MULTIPLIER=2, MAX=10. So bases by attempt:
        # attempt 1 → 5s, attempt 2+ → capped at 10s. Jitter ±25%.
        from nemo_gym.openai_utils import RETRY_MAX_BACKOFF_SECONDS

        attempt_1 = [_next_backoff(1) for _ in range(50)]
        assert all(5.0 * 0.74 <= s <= 5.0 * 1.26 for s in attempt_1), attempt_1

        # All subsequent attempts cap at RETRY_MAX_BACKOFF_SECONDS (× jitter).
        for attempt in (2, 3, 5, 20):
            samples = [_next_backoff(attempt) for _ in range(20)]
            assert all(s <= RETRY_MAX_BACKOFF_SECONDS * 1.26 for s in samples), (attempt, samples)
            assert all(s >= RETRY_MAX_BACKOFF_SECONDS * 0.74 for s in samples), (attempt, samples)

    async def test_request_retries_then_succeeds_on_transient_502(self) -> None:
        client = NeMoGymAsyncOpenAI(api_key="k", base_url="http://x")
        call_log: list[int] = []

        async def fake_request(**_: object) -> MagicMock:
            call_log.append(1)
            if len(call_log) < 3:
                return _mock_response(status=502)
            return _mock_response(status=200)

        with (
            patch.object(openai_utils, "request", side_effect=fake_request),
            patch.object(openai_utils, "sleep", new=AsyncMock()),
        ):
            resp = await client._request(method="GET", url="http://x/y")
            assert resp.status == 200
            assert len(call_log) == 3

    async def test_request_raises_after_max_tries(self) -> None:
        client = NeMoGymAsyncOpenAI(api_key="k", base_url="http://x")
        call_log: list[int] = []

        async def fake_request(**_: object) -> MagicMock:
            call_log.append(1)
            return _mock_response(status=429)

        async def fake_raise_for_status(_resp: object) -> None:
            raise RuntimeError("upstream 429")

        with (
            patch.object(openai_utils, "request", side_effect=fake_request),
            patch.object(openai_utils, "sleep", new=AsyncMock()),
            patch.object(openai_utils, "raise_for_status", side_effect=fake_raise_for_status),
        ):
            with pytest.raises(RuntimeError, match="upstream 429"):
                await client._request(method="GET", url="http://x/y")
            # Exactly RETRY_MAX_TRIES attempts, no infinite loop on 429.
            assert len(call_log) == RETRY_MAX_TRIES

    async def test_request_honors_retry_after_header(self) -> None:
        client = NeMoGymAsyncOpenAI(api_key="k", base_url="http://x")
        call_log: list[int] = []
        sleep_calls: list[float] = []

        async def fake_request(**_: object) -> MagicMock:
            call_log.append(1)
            if len(call_log) == 1:
                return _mock_response(status=429, retry_after="7")
            return _mock_response(status=200)

        async def fake_sleep(seconds: float) -> None:
            sleep_calls.append(seconds)

        with (
            patch.object(openai_utils, "request", side_effect=fake_request),
            patch.object(openai_utils, "sleep", new=fake_sleep),
        ):
            resp = await client._request(method="GET", url="http://x/y")
            assert resp.status == 200
            assert sleep_calls == [7.0]

    async def test_semaphore_caps_concurrent_requests(self) -> None:
        client = NeMoGymAsyncOpenAI(api_key="k", base_url="http://x", max_concurrent_requests=2)
        in_flight = 0
        max_in_flight = 0
        gate = asyncio.Event()

        async def fake_request(**_: object) -> MagicMock:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await gate.wait()
            in_flight -= 1
            return _mock_response(status=200)

        with patch.object(openai_utils, "request", side_effect=fake_request):
            tasks = [asyncio.create_task(client._request(method="GET", url="http://x/y")) for _ in range(5)]
            await asyncio.sleep(0.05)
            # Semaphore bounds how many fake_request bodies are simultaneously inside.
            assert max_in_flight == 2
            gate.set()
            await asyncio.gather(*tasks)

    async def test_no_semaphore_when_unset(self) -> None:
        client = NeMoGymAsyncOpenAI(api_key="k", base_url="http://x")
        assert client._get_semaphore() is None


class TestNeMoGymResponseCreateParamsNonStreaming:
    def test_seed_rejected_at_top_level(self) -> None:
        """seed is not part of the OpenAI Responses schema; it must be passed via metadata.extra_body."""
        with pytest.raises(ValidationError):
            NeMoGymResponseCreateParamsNonStreaming(input="hello", seed=42)

    def test_seed_via_metadata_extra_body(self) -> None:
        """seed passed through metadata.extra_body round-trips through the strict schema."""
        params = NeMoGymResponseCreateParamsNonStreaming(input="hello", metadata={"extra_body": '{"seed": 42}'})
        assert params.metadata["extra_body"] == '{"seed": 42}'

    def test_unknown_field_still_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            NeMoGymResponseCreateParamsNonStreaming(input="hello", not_a_real_field=1)
