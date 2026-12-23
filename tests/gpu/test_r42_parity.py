import json
import os
from pathlib import Path

import pytest


@pytest.mark.gpu
def test_r42_uit_parity_evidence():
    setting = os.environ.get("GEOCERA_R42_PARITY")
    if not setting:
        pytest.skip("Set GEOCERA_R42_PARITY to the verified forty-slot output directory")
    root = Path(setting)
    rows = [row for code in "ABCD" for row in json.loads((root / f"{code}.json").read_bytes())]
    assert len({row["slot_id"] for row in rows}) == len(rows) == 40
    for row in rows:
        assert row["cpu"]["pass"], row["sample_id"]
        assert row["gpu"]["pass"], row["sample_id"]
        assert row["gpu"]["keep_pixel_error"] == 0
