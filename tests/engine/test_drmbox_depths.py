"""DRMBox depth rounding: both faces of a box put their nodes on the same depth floats.

A box 32.5 m deep every 2.5 m has 14 depth levels; a node at 10 m is at exactly 0.01
(not 0.009999999999999998), so receivers at one depth share one level in run_inter.
"""

from shakermaker.sl_extensions import DRMBox


def test_drmbox_faces_share_depth_levels():
    box = DRMBox([6.59, 0.0, 0.0], [2, 2, 12], [0.0025] * 3, {"name": "box"})
    z = [box.get_station_by_id(i).x[2] for i in range(box.nstations)]
    assert 0.01 in z and 0.009999999999999998 not in z
    assert len(set(z)) == 14            # 0 to 32.5 m every 2.5 m, both faces on the same floats
