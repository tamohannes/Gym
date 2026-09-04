# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from omegaconf import OmegaConf

from responses_api_agents.harbor_agent.app import HarborAgent, HarborAgentConfig
from responses_api_agents.harbor_agent.custom_envs.singularity.singularity import (
    SCIPROBE_VERIFIER_ISOLATION_PROFILE,
)


CONFIG_PATH = Path(__file__).parents[1] / "configs" / "harbor_agent_sciprobe.yaml"
README_PATH = Path(__file__).parents[1] / "README.md"


def _load_config(monkeypatch, tmp_path: Path) -> dict:
    tasks_dir = tmp_path / "bank" / "tasks"
    tasks_dir.mkdir(parents=True)
    monkeypatch.setenv("SCIPROBE_HARBOR_TASKS_DIR", str(tasks_dir))
    config = OmegaConf.to_container(OmegaConf.load(CONFIG_PATH), resolve=True)
    assert isinstance(config, dict)
    return config["harbor_agent"]["responses_api_agents"]["harbor_agent"]


def test_sciprobe_config_matches_exported_row_contract(monkeypatch, tmp_path: Path) -> None:
    raw = _load_config(monkeypatch, tmp_path)
    # The Gym launcher injects these service coordinates after loading the asset
    # config; add representative values so this test exercises the real Pydantic
    # model rather than only parsing YAML.
    config = HarborAgentConfig.model_validate({**raw, "name": "harbor_agent", "host": "127.0.0.1", "port": 8080})

    assert set(config.harbor_datasets) == {"sciprobe"}
    assert Path(config.harbor_datasets["sciprobe"].local_dataset_path).name == "tasks"
    assert config.harbor_agent_kwargs["collect_rollout_details"] is True
    assert config.harbor_agent_kwargs["trajectory_config"] == {"raw_content": True}
    assert config.harbor_agent_kwargs["enable_summarize"] is False
    assert config.harbor_environment_kwargs["verifier_isolation_profile"] == (SCIPROBE_VERIFIER_ISOLATION_PROFILE)

    alias, task_name = HarborAgent._parse_instance_id("sciprobe::s001__count-lines")
    assert alias in config.harbor_datasets
    assert task_name == "s001__count-lines"


def test_sciprobe_readme_uses_current_bank_validation_cli() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert "sciprobe probes validate-harbor --bank <bank>" in readme
    assert "sciprobe probes validate-harbor <bank>" not in readme
    for runtime_dependency in ("Python 3", "FastAPI", "Uvicorn", "scientific packages"):
        assert runtime_dependency in readme
