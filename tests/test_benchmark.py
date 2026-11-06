import pandas as pd
import pytest

from rl_energy.benchmark import check_study, choose_config


def test_ofat_guards_and_validation_only_selection():
    good = dict(
        seeds=[7, 19],
        q_variants={
            "base": {},
            "a": {"alpha": 0.1},
            "g": {"gamma": 0.9},
            "e": {"epsilon_decay": 0.99},
        },
    )
    check_study(good)
    good["q_variants"]["bad"] = {"alpha": 0.1, "gamma": 0.9}
    with pytest.raises(ValueError):
        check_study(good)
    # Seed-average reward, rather than the single lucky best run, determines choice.
    frame = pd.DataFrame(
        {
            "variant": ["a", "a", "b", "b"],
            "reward": [-10, -2, -5, -5],
            "test_bill": [0, 0, 100, 100],
        }
    )
    assert choose_config(frame) == "b"
    frame["test_bill"] = [1000, 1000, -1, -1]
    assert choose_config(frame) == "b"
