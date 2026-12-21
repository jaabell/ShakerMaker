"""rupture_velocity_ratio: 'auto' keeps the FFSP alpha iteration (kernel flag -1); a number fixes alpha."""
import pytest

from shakermaker.ffspsource import _vr_ratio_to_kernel


@pytest.mark.parametrize('value', ['auto', 'AUTO', b'auto'])
def test_auto_maps_to_kernel_flag(value):
    assert _vr_ratio_to_kernel(value) == -1.0


@pytest.mark.parametrize('value, expected', [(0.8, 0.8), ('0.8', 0.8), (2, 2.0)])
def test_number_fixes_alpha(value, expected):
    assert _vr_ratio_to_kernel(value) == pytest.approx(expected)


@pytest.mark.parametrize('value', [0, -0.5, 2.5, 'fast'])
def test_invalid_values_raise(value):
    with pytest.raises(ValueError):
        _vr_ratio_to_kernel(value)
