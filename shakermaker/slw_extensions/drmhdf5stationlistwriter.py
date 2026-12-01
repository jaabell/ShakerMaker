from shakermaker.slw_extensions import hdf5stationlistwriter as _hw
from shakermaker.slw_extensions.hdf5stationlistwriter import HDF5StationListWriter
from shakermaker.sl_extensions import DRMBox
from shakermaker.station import Station
from shakermaker.version import shakermaker_version
import h5py
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_trapezoid
import datetime
import os


def _interpolate(told, yold, tnew):
    """Interpolate yold(told) onto tnew, clamping outside the sampled range."""
    return interp1d(told, yold,
                    fill_value=(yold[0], yold[-1]),
                    bounds_error=False)(tnew)


class DRMHDF5StationListWriter(HDF5StationListWriter):
    """HDF5 writer for DRM output (.h5drm format).

    Extends HDF5StationListWriter with DRM-specific groups and datasets:
    ``/DRM_Data``, ``/DRM_QA_Data``, ``/DRM_Metadata``.

    Supports two writing modes:

    - **'progressive'** (default / recommended): stations are interpolated
      onto the output grid as they arrive and written in blocks of rows (one
      write per dataset and one flush per block; the block size comes from the
      available RAM, see ``hdf5stationlistwriter._block_stations``).  Requires
      ``tmin``, ``tmax``, ``dt``.  RAM is bounded by the block, not by the
      number of stations -- essential for large DRM meshes (8 000+ stations).
      The QA station is written to ``/DRM_QA_Data`` as soon as it arrives.
      ``/DRM_Data.attrs['n_written']`` counts the boundary stations written so
      far (a count, not a row position: rows past it are unwritten zeros only
      when the stations arrived in index order).

    - **'legacy'**: accumulates all responses in RAM and writes at
      ``close()``.  Compatible with JAA workflows.

    Accepts DRMBox, SurfaceGrid, and PointCloudDRMReceiver station lists.
    """

    def __init__(self, filename):
        HDF5StationListWriter.__init__(self, filename)

        self._h5file = None

        # Legacy mode accumulators
        self._velocities = {}
        self._tstart = np.inf
        self._tend   = -np.inf
        self._dt     = 0.0

        # Progressive mode
        self._progressive_mode = False
        self._t_final = None
        self._axis = None   # (tmin, tmax, dt) from initialize, if given

    # -------------------------------------------------------------------------
    # initialize
    # -------------------------------------------------------------------------

    def initialize(self, 
                    station_list, num_samples,
                    tmin=None, tmax=None, dt=None,
                    writer_mode='progressive'):
        """Initialize DRM HDF5 writer.

        Parameters
        ----------
        station_list : DRMBox | SurfaceGrid | PointCloudDRMReceiver
            DRM station collection.
        num_samples : int
            Number of time samples (used only in legacy mode).
        tmin, tmax, dt : float
            Time window parameters.  Required for progressive mode.
        writer_mode : str
            ``'progressive'`` (default) or ``'legacy'``.
        """
        from shakermaker.sl_extensions import DRMBox
        try:
            from shakermaker.sl_extensions.SurfaceGrid import SurfaceGrid
            _sg_type = SurfaceGrid
        except ImportError:
            _sg_type = None
        try:
            from shakermaker.sl_extensions.PointCloudDRMReceiver import PointCloudDRMReceiver
            _pc_type = PointCloudDRMReceiver
        except ImportError:
            _pc_type = None

        valid_types = [DRMBox]
        if _sg_type:  valid_types.append(_sg_type)
        if _pc_type:  valid_types.append(_pc_type)
        assert isinstance(station_list, tuple(valid_types)), (
            "DRMHDF5StationListWriter.initialize - 'station_list' should be "
            "DRMBox, SurfaceGrid or PointCloudDRMReceiver")

        valid_modes = ('legacy', 'progressive')
        if writer_mode not in valid_modes:
            raise ValueError(
                f"writer_mode='{writer_mode}' is invalid. "
                f"Valid options: {valid_modes}")

        if writer_mode == 'progressive' and (tmin is None or tmax is None or dt is None):
            raise ValueError(
                "Progressive mode requires tmin, tmax, and dt.\n"
                "Example: initialize(receivers, nsamples, "
                "tmin=0, tmax=100, dt=0.05, writer_mode='progressive')")

        if self._filename is None or self._filename == "":
            self._filename = "DRMcase.hdf5"

        self._h5file = h5py.File(self._filename, mode="w")

        # DRM-specific groups
        grp_drm_data    = self._h5file.create_group("/DRM_Data")
        grp_drm_qa_data = self._h5file.create_group("/DRM_QA_Data")
        self._h5file.create_group("/DRM_Metadata")

        # nstations excludes the QA station (always the last one)
        self.nstations    = station_list.nstations - 1
        self.station_list = station_list

        # Geometry datasets -- always known at init
        grp_drm_data.create_dataset("xyz",      (self.nstations, 3), dtype=np.double)
        grp_drm_data.create_dataset("internal", (self.nstations,),   dtype=bool)
        grp_drm_data.create_dataset(
            "data_location",
            data=np.arange(0, self.nstations, dtype=np.int32) * 3)
        grp_drm_qa_data.create_dataset("xyz", (1, 3), dtype=np.double)

        if writer_mode == 'progressive':
            self._progressive_mode = True
            self._dt      = dt
            self._tstart  = tmin
            self._tend    = tmax
            self._t_final = np.arange(tmin, tmax, dt)
            ns = len(self._t_final)
            grp_metadata = self._h5file['DRM_Metadata']

            meta_to_write = {
                "dt": self._dt,
                "tstart": self._tstart,
                "tend": self._tend,
                "nt": ns,
                "writer_mode": writer_mode,
            }
            for key, value in meta_to_write.items():
                if key not in grp_metadata:
                    grp_metadata.create_dataset(key, data=value)

            # Pre-allocate velocity / displacement / acceleration datasets.
            # /DRM_Data: chunks of whole stations, about 64 KB each (see
            # _chunk_rows); the QA station keeps its single (3, ns) chunk.
            for grp, nrows in [(grp_drm_data, self.nstations),
                               (grp_drm_qa_data, 1)]:
                crow = _hw._chunk_rows(ns, nrows)
                for name in ("velocity", "displacement", "acceleration"):
                    grp.create_dataset(name,
                                       (3 * nrows, ns), dtype=np.double,
                                       chunks=(crow, ns))

            # Boundary stations are buffered and written in blocks of rows.
            self._block = _hw._block_stations(ns, max(self.nstations, 1))
            self._buf_idx = np.empty(self._block, dtype=np.int64)
            self._buf_xyz = np.empty((self._block, 3))
            self._buf_int = np.empty(self._block, dtype=bool)
            self._buf_vel = np.empty((self._block, 3, ns))
            self._nbuf = 0

        else:
            # Legacy: signal datasets created at close()
            self._progressive_mode = False
            if tmin is not None and tmax is not None and dt is not None:
                self._axis = (tmin, tmax, dt)

    # -------------------------------------------------------------------------
    # write_metadata
    # -------------------------------------------------------------------------

    def write_metadata(self, metadata):
        """Write simulation metadata to /DRM_Metadata."""
        assert self._h5file, \
            "DRMHDF5StationListWriter.write_metadata - uninitialized HDF5 file"

        grp_metadata = self._h5file['DRM_Metadata']

        metadata = dict(metadata)   # don't mutate caller's dict
        metadata["created_by"]   = "---"   # os.getlogin() fails on Slurm
        metadata["program_used"] = f"ShakerMaker version {shakermaker_version}"
        metadata["created_on"]   = datetime.datetime.now().strftime(
            "%d-%b-%Y (%H:%M:%S.%f)")

        for key, value in metadata.items():
            if key not in grp_metadata:
                grp_metadata.create_dataset(key, data=value)

    # -------------------------------------------------------------------------
    # write_station
    # -------------------------------------------------------------------------

    def write_station(self, station, index):
        """Write a single DRM station.

        The QA station (last in the list, name=='QA') is written to
        /DRM_QA_Data; all others go to /DRM_Data.
        """
        assert self._h5file, \
            "DRMHDF5StationListWriter.write_station - uninitialized HDF5 file"
        assert isinstance(station, Station), \
            "DRMHDF5StationListWriter.write_station - 'station' should be Station"

        zz, ee, nn, t = station.get_response()
        is_QA = (station.metadata.get("name") == "QA")

        if self._progressive_mode and not is_QA:
            # geometry and signals go to the block buffer
            self._buffer_station(index, station, zz, ee, nn, t)
            return

        if not is_QA and index < self.nstations:
            self._h5file['DRM_Data/xyz'][index, :]   = station.x
            self._h5file['DRM_Data/internal'][index] = station.is_internal
        else:
            self._h5file['DRM_QA_Data/xyz'][0, :] = station.x

        if self._progressive_mode:
            self._write_qa_progressive(zz, ee, nn, t)
        else:
            self._velocities[index] = (zz, ee, nn, t, is_QA)
            self._tstart = min(t[0],  self._tstart)
            self._tend   = max(t[-1], self._tend)
            self._dt     = t[1] - t[0]

    # -------------------------------------------------------------------------
    # progressive mode  (internal)
    # -------------------------------------------------------------------------

    def _on_grid(self, t, y):
        """y(t) on the output grid: a copy when t is already that grid, else
        np.interp with the end values held (the rule of _interpolate)."""
        tf = self._t_final
        if t.shape == tf.shape and np.array_equal(t, tf):
            return y
        return np.interp(tf, t, y, left=y[0], right=y[-1])

    def _buffer_station(self, index, station, zz, ee, nn, t):
        """Put one boundary station, on the output grid, into the block buffer.

        The buffer holds its own copy, so the caller may clear the station's
        response right after this call.
        """
        k = self._nbuf
        self._buf_idx[k] = index
        self._buf_xyz[k] = station.x
        self._buf_int[k] = station.is_internal
        for c, y in enumerate((ee, nn, zz)):            # rows 3i, 3i+1, 3i+2 = E, N, Z
            self._buf_vel[k, c] = self._on_grid(t, y)
        self._nbuf += 1
        if self._nbuf == self._block:
            self._flush_block()

    def _flush_block(self):
        """Write the buffered boundary stations to /DRM_Data: one slice per
        dataset for every run of contiguous indices, then one flush."""
        n = self._nbuf
        if n == 0:
            return
        idx = self._buf_idx[:n]
        order = np.argsort(idx, kind='stable')
        idx = idx[order]
        vel = self._buf_vel[:n][order]                   # (n, 3, nt)
        nt = vel.shape[2]
        acc, dis = _hw._derive(vel.reshape(3 * n, nt), self._t_final, self._dt)
        acc = acc.reshape(n, 3, nt); dis = dis.reshape(n, 3, nt)
        xyz = self._buf_xyz[:n][order]; internal = self._buf_int[:n][order]
        d = self._h5file['DRM_Data']
        breaks = np.flatnonzero(np.diff(idx) != 1) + 1
        for a, b in zip(np.r_[0, breaks], np.r_[breaks, n]):
            i0, i1 = int(idx[a]), int(idx[b - 1]) + 1
            d['xyz'][i0:i1] = xyz[a:b]
            d['internal'][i0:i1] = internal[a:b]
            d['velocity'][3 * i0:3 * i1] = vel[a:b].reshape(-1, nt)
            d['displacement'][3 * i0:3 * i1] = dis[a:b].reshape(-1, nt)
            d['acceleration'][3 * i0:3 * i1] = acc[a:b].reshape(-1, nt)
        # boundary stations written so far (a count, not a row position)
        d.attrs['n_written'] = int(d.attrs.get('n_written', 0)) + n
        self._h5file.flush()
        self._nbuf = 0

    def _write_qa_progressive(self, zz, ee, nn, t):
        """Interpolate, derive, integrate and write the QA station."""
        vel = np.array([self._on_grid(t, y) for y in (ee, nn, zz)])
        acc, dis = _hw._derive(vel, self._t_final, self._dt)
        grp = self._h5file['DRM_QA_Data']
        grp['velocity'][...] = vel
        grp['displacement'][...] = dis
        grp['acceleration'][...] = acc
        self._h5file.flush()

    # -------------------------------------------------------------------------
    # close
    # -------------------------------------------------------------------------

    def close(self):
        """Finalize and close the DRM HDF5 file.

        Progressive: write the last, partial block and close.
        Legacy: interpolate/integrate all accumulated data in batch.
        """
        if self._progressive_mode:
            self._flush_block()
            print("[WRITER] Progressive mode: closing file (all data written)")
            self._h5file.close()
            return

        # --- Legacy batch write ---
        if self._axis is not None:
            # Same grid as progressive mode: tmin, tmax and the nominal dt.
            self._tstart, self._tend, self._dt = self._axis
            t_final = np.arange(self._tstart, self._tend, self._dt)
        else:
            # Writer used outside the engine: the stations' own grid, with the
            # sample count rounded so round-off in dt cannot add a sample.
            n = int(round((self._tend - self._tstart) / self._dt)) + 1
            t_final = self._tstart + self._dt * np.arange(n)
        num_samples = len(t_final)

        grp_drm_data    = self._h5file['DRM_Data/']
        grp_drm_qa_data = self._h5file['DRM_QA_Data/']

        for grp, nrows in [(grp_drm_data, self.nstations),
                           (grp_drm_qa_data, 1)]:
            grp.create_dataset("velocity",
                               (3 * nrows, num_samples), dtype=np.double,
                               chunks=(3, num_samples))
            grp.create_dataset("displacement",
                               (3 * nrows, num_samples), dtype=np.double,
                               chunks=(3, num_samples))
            grp.create_dataset("acceleration",
                               (3 * nrows, num_samples), dtype=np.double,
                               chunks=(3, num_samples))

            grp_metadata = self._h5file['DRM_Metadata']
            meta_to_write = {
                "dt": self._dt,
                "tstart": self._tstart,
                "tend": self._tend,
                "nt": num_samples,
                "writer_mode": "legacy",
            }

            for key, val in meta_to_write.items():
                if key not in grp_metadata:
                    grp_metadata.create_dataset(key, data=val)

        for index, (zz, ee, nn, t, is_QA) in self._velocities.items():
            ve = _interpolate(t, ee, t_final)
            vn = _interpolate(t, nn, t_final)
            vz = _interpolate(t, zz, t_final)

            dt = self._dt
            Nt = len(ve)
            ae = np.zeros(Nt); ae[1:] = (ve[1:] - ve[:-1]) / dt
            an = np.zeros(Nt); an[1:] = (vn[1:] - vn[:-1]) / dt
            az = np.zeros(Nt); az[1:] = (vz[1:] - vz[:-1]) / dt

            de = cumulative_trapezoid(ve, t_final, initial=0.)
            dn = cumulative_trapezoid(vn, t_final, initial=0.)
            dz = cumulative_trapezoid(vz, t_final, initial=0.)

            if not is_QA:
                row = 3 * index
                grp = self._h5file['DRM_Data']
            else:
                row = 0
                grp = self._h5file['DRM_QA_Data']

            grp['velocity'][row,     :] = ve
            grp['velocity'][row + 1, :] = vn
            grp['velocity'][row + 2, :] = vz
            grp['displacement'][row,     :] = de
            grp['displacement'][row + 1, :] = dn
            grp['displacement'][row + 2, :] = dz
            grp['acceleration'][row,     :] = ae
            grp['acceleration'][row + 1, :] = an
            grp['acceleration'][row + 2, :] = az

        self._h5file.close()


HDF5StationListWriter.register(DRMHDF5StationListWriter)
