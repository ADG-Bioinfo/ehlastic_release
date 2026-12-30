from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

NPZ = Path(__file__).resolve().parents[1] / "src" / "ehlastic" / "data" / "ehlastic_coefs.npz"


@pytest.fixture(scope="session")
def coefficients():
    with np.load(NPZ, allow_pickle=False) as archive:
        return SimpleNamespace(**{key: archive[key] for key in archive.files})
