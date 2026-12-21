import unittest

from shakermaker.crustmodel import CrustModel
from shakermaker.ffspsource import FFSPSource


def make_source(nsubx, nsuby):
    crust = CrustModel(2)
    crust.add_layer(15.000, 5.50, 3.14, 2.50, 1000.0, 1000.0)
    crust.add_layer(0.000, 7.00, 4.00, 2.67, 1000.0, 1000.0)
    return FFSPSource(
        id_sf_type=8, freq_min=0.01, freq_max=24.0,
        fault_length=30.0, fault_width=16.0,
        x_hypc=15.0, y_hypc=8.0, depth_hypc=8.0,
        xref_hypc=0.0, yref_hypc=0.0,
        magnitude=6.0, fc_main_1=0.09, fc_main_2=3.0,
        rv_avg=3.0, ratio_rise=0.3,
        strike=358.0, dip=40.0, rake=113.0,
        pdip_max=15.0, prake_max=30.0,
        nsubx=nsubx, nsuby=nsuby, nb_taper_trbl=[5, 5, 5, 5],
        seeds=[52, 448, 4446], id_ran1=1, id_ran2=1,
        angle_north_to_x=0.0, is_moment=3,
        crust_model=crust, output_name="FFSP_TEST", verbose=False,
    )


class TestGridPowerOfTwo(unittest.TestCase):
    # run() validates the grid before calling the Fortran kernel, so these cases never reach fourn
    def test_rejects_grids_that_are_not_powers_of_two(self):
        for nsubx, nsuby in ((17, 13), (18, 14), (16, 12), (24, 8), (1, 8)):
            with self.subTest(nsubx=nsubx, nsuby=nsuby):
                with self.assertRaisesRegex(ValueError, "powers of 2"):
                    make_source(nsubx, nsuby).run()


if __name__ == "__main__":
    unittest.main()
