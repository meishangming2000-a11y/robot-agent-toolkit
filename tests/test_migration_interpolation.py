from types import SimpleNamespace

import numpy as np

from dexhand_agent.migration import FixedRateAdapter


def test_legal_boundary_target_is_preserved_exactly_without_roundoff_overshoot():
    before = np.full(27, -1.984389156012127)
    target = np.full(27, 2.8973)
    adapter = object.__new__(FixedRateAdapter)
    adapter.runtime = SimpleNamespace(_validate=lambda action: ('move', .25, target))
    adapter.data = SimpleNamespace(ctrl=before)
    actual = adapter.macro_controls({})
    assert len(actual) == 5
    assert all(np.all((-2.8973 <= row) & (row <= 2.8973)) for row in actual)
    np.testing.assert_array_equal(actual[-1], target)
    assert actual[-1] is not target
