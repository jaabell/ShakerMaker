"""Stage 0: grouping by hash table on rank 0 alone.

The cases put receivers every 2.5 m with a 5 m receiver-depth tolerance, so
some depth differences equal the tolerance exactly, and one case splits the
geometry into several blocks of stations."""

import h5py
import numpy as np
import pytest

import shakermaker.shakermaker as sm
from shakermaker.crustmodel import CrustModel
from shakermaker.faultsource import FaultSource
from shakermaker.pointsource import PointSource
from shakermaker.sl_extensions import DRMBox

pytest.importorskip("numba")

DATASETS = ("pairs_to_compute", "dh_of_pairs", "dv_of_pairs", "zrec_of_pairs",
            "zsrc_of_pairs", "pair_to_slot", "delta_h", "delta_v_rec", "delta_v_src",
            "nstations", "nsources")


def _model(nx, nz, nel, h):
    crust = CrustModel(2)
    crust.add_layer(1.0, 2.75, 1.57, 2.50, 1000.0, 1000.0)
    crust.add_layer(0.0, 5.50, 3.14, 2.50, 1000.0, 1000.0)
    src = []
    for i in range(nx):
        for j in range(nz):
            s = (j + 0.5) / nz * 4.0
            src.append(PointSource([(i + 0.5) / nx * 8.0, 4.0 + s * np.cos(np.radians(40.0)),
                                    1.0 + s * np.sin(np.radians(40.0))], [0.0, 40.0, 90.0]))
    box = DRMBox([0.0, 0.0, 0.0], nel, [h, h, h], metadata={"name": "stage0"})
    return sm.ShakerMaker(crust, FaultSource(src, metadata={"name": "stage0"}), box)


def _maps_equal(a, b):
    with h5py.File(a, "r") as fa, h5py.File(b, "r") as fb:
        assert set(fa.keys()) == set(fb.keys())
        for k in DATASETS:
            x, y = np.asarray(fa[k][()]), np.asarray(fb[k][()])
            assert x.dtype == y.dtype and x.shape == y.shape, k
            assert np.array_equal(x, y), k


@pytest.mark.parametrize("tol", [(0.040, 0.005, 0.200), (0.040, 0.002, 0.200),
                                 (0.010, 0.002, 0.012)])
def test_blocks_do_not_change_the_map(tmp_path, monkeypatch, tol):
    """The geometry is computed one block of stations at a time; the map must
    not depend on the block size."""
    model = _model(12, 6, [6, 6, 6], 0.0025)
    dh, dvr, dvs = tol
    monkeypatch.setattr(sm, "_S0_BLOCK_PAIRS", 1 << 21)
    model.gen_pairs(str(tmp_path / "whole"), delta_h=dh, delta_v_rec=dvr,
                    delta_v_src=dvs, showProgress=False)
    monkeypatch.setattr(sm, "_S0_BLOCK_PAIRS", 600)           # 8 stations per block
    model.gen_pairs(str(tmp_path / "blocks"), delta_h=dh, delta_v_rec=dvr,
                    delta_v_src=dvs, showProgress=False)
    _maps_equal(tmp_path / "whole_map.h5", tmp_path / "blocks_map.h5")


@pytest.mark.parametrize("tol", [(0.040, 0.005, 0.200), (0.010, 0.002, 0.012)])
def test_slots_cover_their_pairs(tmp_path, tol):
    """Every pair maps to a slot, each slot's representative pair maps to itself,
    and the slots are fewer than the pairs (receivers 2.5 m apart share slots)."""
    model = _model(12, 6, [6, 6, 6], 0.0025)
    dh, dvr, dvs = tol
    model.gen_pairs(str(tmp_path / "m"), delta_h=dh, delta_v_rec=dvr,
                    delta_v_src=dvs, showProgress=False)
    with h5py.File(tmp_path / "m_map.h5", "r") as f:
        p2s, rep = f["pair_to_slot"][()], f["pairs_to_compute"][()]
        nsrc = int(f["nsources"][()])
    n_slots = len(rep)
    assert p2s.min() >= 0 and p2s.max() == n_slots - 1 and n_slots < len(p2s)
    assert np.array_equal(p2s[rep[:, 0] * nsrc + rep[:, 1]], np.arange(n_slots))
