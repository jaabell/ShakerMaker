"""correlation_model: the default keeps the FFSP law (Mai and Beroza 2002, with its caps);
'custom' and correlation_limits=False change the lengths the kernel uses."""
import numpy as np
import pytest

from shakermaker.crustmodel import CrustModel
from shakermaker.ffspsource import FFSPSource, _correlation_to_kernel

MW = 5.6
FAULT_LENGTH, FAULT_WIDTH = 9.0, 3.0
LAW_STRIKE, LAW_DIP = 10 ** (-2.5 + MW / 2), 10 ** (-1.5 + MW / 3)   # Mai and Beroza (2002), km


def make_source(**kw):
    crust = CrustModel(2)
    crust.add_layer(5.0, 5.11, 3.04, 2.552, 304.0, 152.0)
    crust.add_layer(0.0, 6.5, 3.7, 2.73, 360.0, 180.0)
    return FFSPSource(
        id_sf_type=8, freq_min=0.1, freq_max=24.0,
        fault_length=FAULT_LENGTH, fault_width=FAULT_WIDTH,
        x_hypc=4.5, y_hypc=1.5, depth_hypc=1.909538931,
        xref_hypc=0.0, yref_hypc=0.0,
        magnitude=MW, fc_main_1=0.09, fc_main_2=3.0,
        rv_avg=2.7, ratio_rise=0.3,
        strike=336.0, dip=70.0, rake=-10.0,
        pdip_max=10.0, prake_max=20.0,
        nsubx=32, nsuby=16, nb_taper_trbl=[5, 5, 5, 5],
        seeds=[52, 448, 4446], id_ran1=1, id_ran2=1,
        angle_north_to_x=0.0, is_moment=3,
        crust_model=crust, output_name="FFSP_TEST", verbose=False, **kw)


def run(**kw):
    source = make_source(**kw)
    source.run()
    used = (source.params['correlation_length_strike_used'], source.params['correlation_length_dip_used'])
    return source.all_realizations['slip'], np.array(used)


@pytest.mark.parametrize('model, flag', [('mai_beroza_2002', 1), ('graves_2005', 2),
                                         ('somerville_1999', 3), ('graves_pitarka_2010', 4)])
def test_laws_map_to_kernel_flags(model, flag):
    assert _correlation_to_kernel(model, None, True) == (flag, -1.0, -1.0, 1)


def test_custom_passes_lengths_and_limits():
    assert _correlation_to_kernel('custom', (2.0, 1.5), False) == (0, 2.0, 1.5, 0)


@pytest.mark.parametrize('kw', [dict(correlation_model='mai'),
                                dict(correlation_model='custom'),
                                dict(correlation_model='custom', correlation_length=(1.0, 0.0)),
                                dict(correlation_model='graves_2005', correlation_length=(1.0, 1.0))])
def test_invalid_inputs_raise(kw):
    with pytest.raises(ValueError):
        make_source(**kw)


def test_default_is_mai_beroza_with_caps():
    slip_default, used = run()
    # a_dip is capped at 0.7 W; a_strike = 10**(-2.5 + Mw/2) is below its caps
    np.testing.assert_allclose(used, (LAW_STRIKE, 0.7 * FAULT_WIDTH), rtol=1e-5)
    slip_explicit, _ = run(correlation_model='mai_beroza_2002')
    np.testing.assert_array_equal(slip_default, slip_explicit)


def test_custom_without_limits_uses_the_given_lengths():
    slip_default, _ = run()
    slip_custom, used = run(correlation_model='custom', correlation_length=(LAW_STRIKE, LAW_DIP),
                            correlation_limits=False)
    np.testing.assert_allclose(used, (LAW_STRIKE, LAW_DIP), rtol=1e-5)
    assert not np.allclose(slip_custom, slip_default)
