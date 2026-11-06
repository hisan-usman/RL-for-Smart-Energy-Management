import numpy as np
import pytest

from rl_energy.agents import QAgent, QConfig


def test_bellman_update_and_terminal():
    a = QAgent(np.arange(30), QConfig(alpha=0.5, gamma=0.9), 3)
    state = (0, 0, 0, 0)
    nxt = (1, 0, 0, 0)
    a.q[nxt] = [200, 2, 3, 4, 5]
    mask = np.array([False, True, True, True, True])
    a.update(state, 2, -1, nxt, mask, False)
    assert a.q[state][2] == pytest.approx(0.5 * (-1 + 0.9 * 5))
    a.update(state, 2, -2, nxt, mask, True)
    assert a.q[state][2] == pytest.approx(0.5 * (1.75 - 2))


def test_masking_and_save_load(tmp_path):
    a = QAgent(np.arange(30), QConfig(), 3)
    state = (0, 0, 0, 0)
    mask = np.array([False, False, True, False, False])
    assert all(a.act(state, mask, 1.0) == 2 for _ in range(30))
    path = tmp_path / "q.npz"
    a.save(path)
    b = QAgent.load(path)
    np.testing.assert_array_equal(a.q, b.q)
    np.testing.assert_array_equal(a.demand_edges, b.demand_edges)


def test_double_dqn_selection_evaluation_and_terminal():
    torch = pytest.importorskip("torch")
    from rl_energy.deep import double_target

    online = torch.tensor([[9.0, 8.0, 7.0, 6.0, 5.0], [9.0, 8.0, 7.0, 6.0, 5.0]])
    target = torch.tensor([[10.0, 20.0, 30.0, 40.0, 50.0], [10.0, 20.0, 30.0, 40.0, 50.0]])
    mask = torch.tensor([[False, True, True, True, True]] * 2)
    result = double_target(
        online, target, mask, torch.tensor([1.0, 1.0]), torch.tensor([False, True]), 0.9
    )
    np.testing.assert_allclose(result.numpy(), [19.0, 1.0])
