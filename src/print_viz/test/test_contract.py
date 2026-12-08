import glob
import os

import numpy as np

from print_viz.contract import load_contract

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "contracts")


def test_sample_contracts_load():
    files = glob.glob(os.path.join(DATA, "*.json"))
    assert files
    for f in files:
        c = load_contract(f)
        assert len(c) > 0
        assert np.allclose(np.linalg.norm(c.quaternion, axis=1), 1.0, atol=1e-4)
