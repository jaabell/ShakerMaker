"""rupture_velocity_ratio through the kernel: 'auto' is the FFSP default, a number fixes alpha."""
import numpy as np

from shakermaker.crustmodel import CrustModel
from shakermaker.ffspsource import FFSPSource


def make_source(**kw):
    crust = CrustModel(2)
    crust.add_layer(5.0, 5.11, 3.04, 2.552, 304.0, 152.0)
    crust.add_layer(0.0, 6.5, 3.7, 2.73, 360.0, 180.0)
    return FFSPSource(
        id_sf_type=8, freq_min=0.1, freq_max=24.0,
        fault_length=9.0, fault_width=3.0,
        x_hypc=4.5, y_hypc=1.5, depth_hypc=1.909538931,
        xref_hypc=0.0, yref_hypc=0.0,
        magnitude=5.6, fc_main_1=0.09, fc_main_2=3.0,
        rv_avg=2.7, ratio_rise=0.3,
        strike=336.0, dip=70.0, rake=-10.0,
        pdip_max=10.0, prake_max=20.0,
        nsubx=32, nsuby=16, nb_taper_trbl=[5, 5, 5, 5],
        seeds=[52, 448, 4446], id_ran1=1, id_ran2=2,
        angle_north_to_x=0.0, is_moment=3,
        crust_model=crust, output_name="FFSP_TEST", verbose=False, **kw)


def run(**kw):
    source = make_source(**kw)
    source.run()
    return source.all_realizations


def test_auto_is_the_default():
    default, auto = run(), run(rupture_velocity_ratio='auto')
    for key in ('slip', 'rupture_time', 'rise_time', 'peak_time'):
        np.testing.assert_array_equal(default[key], auto[key])


def test_fixed_ratio_is_kept_by_every_realization():
    fixed = run(rupture_velocity_ratio=0.8)
    np.testing.assert_allclose(fixed['metrics']['ave_vr'], 0.8, rtol=1e-6)
    default = run()
    # a slower front than the 'auto' iteration reaches the far end of the fault later
    assert fixed['rupture_time'].max() != default['rupture_time'].max()
