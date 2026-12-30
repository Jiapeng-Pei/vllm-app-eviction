"""APP's guess of the conversation, against the ids that the benchmark client sent."""
import glob
import os

import pytest

from sim.sessions import score

TRACES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "../results/replay/requests/*.gz")))


@pytest.mark.parametrize("path", TRACES, ids=os.path.basename)
def test_accuracy(path):
    n = score(path)
    assert n["later_turns_right"] >= 0.97 * n["later_turns"]
    assert n["first_turns_right"] >= 0.9 * n["first_turns"]
