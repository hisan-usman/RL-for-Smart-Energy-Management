import numpy as np
import pytest

from rl_energy.agents import QAgent, QConfig
from rl_energy.environment import BatteryConfig
from rl_energy.training import train_agent, validate


def test_reproducible_q_training_and_validation_checkpoint(tmp_path):
    days = np.stack([np.ones(24), np.ones(24) * 2])
    config = QConfig(episodes=4)
    paths = []
    for i in range(2):
        agent = QAgent(days, config, 7)
        path, metadata = train_agent(agent, days, days, BatteryConfig(), 7, tmp_path / str(i), 2)
        assert metadata["best_episode"] in [0, 2, 4]
        assert metadata["checkpoint_validation_days"] == 2
        paths.append(path)
    np.testing.assert_array_equal(QAgent.load(paths[0]).q, QAgent.load(paths[1]).q)


def test_deep_training_save_load_and_finite_loss(tmp_path):
    pytest.importorskip("torch")
    from rl_energy.deep import DQNAgent, DQNConfig

    days = np.ones((2, 24)) * 2
    config = DQNConfig(episodes=4, warmup=8, batch_size=4, target_interval=8)
    agent = DQNAgent(config, 9, 4.0)
    path, metadata = train_agent(agent, days, days, BatteryConfig(), 9, tmp_path, 2)
    restored = DQNAgent.load(path)
    assert np.isfinite(validate(restored, days, BatteryConfig())["reward"])
    assert agent.steps == 96
