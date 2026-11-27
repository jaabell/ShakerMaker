from shakermaker.stationlist import StationList
from shakermaker.stationlistwriter import StationListWriter
from shakermaker.station import Station
import h5py
import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_trapezoid


def _interpolate(told, yold, tnew):
    """Interpolate yold(told) onto tnew, clamping outside the sampled range."""
    return interp1d(told, yold,
                    fill_value=(yold[0], yold[-1]),
                    bounds_error=False)(tnew)


def _block_stations(nt, nstations, budget_bytes=None):
    """Stations per write block, from the free RAM of this machine.

    One buffered station holds velocity (3 x nt float64) plus, at flush time,
    acceleration and displacement of the same size: 9 * nt * 8 bytes. The block
    takes min(256 MB, 5 % of the available RAM), so it is sized by the machine and
    never needs a user setting.
    """
    if budget_bytes is None:
        try:
            import psutil
            avail = psutil.virtual_memory().available
        except ImportError:
            avail = 2 * 1024**3
        budget_bytes = min(256 * 1024**2, int(0.05 * avail))
    per_station = 9 * max(int(nt), 1) * 8
    return int(max(1, min(nstations, budget_bytes // per_station)))


def _chunk_rows(nt, nstations, target_bytes=64 * 1024):
    """Rows per HDF5 chunk: whole stations (multiples of 3 rows), about 64 KB.

    Measured for 132 651 stations x 250 samples: write 3.1 s (64 KB), 4.2 s (256 KB),
    8.6 s (1 MB, above the default 1 MB chunk cache), 14.9 s (one station per chunk);
    random single-station read 0.019 ms (64 KB) against 0.02 ms (one station per chunk)
    and 0.72 ms (1 MB)."""
    per_station = 3 * max(int(nt), 1) * 8
    return 3 * int(max(1, min(nstations, target_bytes // per_station)))


def _derive(vel, t_final, dt):
    """Acceleration (backward difference, 0 at the first sample) and displacement
    (cumulative trapezoid from 0) of velocity rows, vectorised over the rows."""
    acc = np.zeros_like(vel)
    acc[:, 1:] = (vel[:, 1:] - vel[:, :-1]) / dt
    dis = cumulative_trapezoid(vel, t_final, initial=0., axis=1)
    return acc, dis


class HDF5StationListWriter(StationListWriter):
    """HDF5 writer for StationList results.

    Supports two writing modes:

    - **'legacy'** (default): accumulates all station responses in memory,
      then interpolates, integrates and writes everything at ``close()``.
      Compatible with all existing JAA workflows.

    - **'progressive'**: each station is interpolated onto the output grid
      when ``write_station()`` is called and written in blocks of rows (one
      write per dataset and one flush per block; the block size comes from
      the available RAM, see ``_block_stations``).  Requires ``tmin``,
      ``tmax`` and ``dt`` to be passed to ``initialize()`` so the datasets
      can be pre-allocated.  RAM is bounded by the block, not by the total
      station count -- critical for large DRM runs (8 000+ stations).
      Signal datasets use chunks of whole stations of about 64 KB
      (``_chunk_rows``).

    ``/Data.attrs['n_written']`` (progressive mode) counts the stations
    written so far. It is a count, not a row position: after a crash, the
    rows past it are unwritten zeros only when the stations arrived in index
    order (the batched Stage 2 may deliver blocks out of order).
    """

    def __init__(self, filename):
        StationListWriter.__init__(self, filename)

        self._h5file = None
        self.nstations = 0

        # Storage for legacy mode (accumulate then flush at close)
        self._velocities = {}
        self._tstart = np.inf
        self._tend   = -np.inf
        self._dt     = 0.0

        # Progressive mode variables
        self._progressive_mode = False
        self._t_final = None
        self._axis = None   # (tmin, tmax, dt) from initialize, if given

    # -------------------------------------------------------------------------
    # initialize
    # -------------------------------------------------------------------------

    def initialize(self, station_list, num_samples,
                   tmin=None, tmax=None, dt=None, writer_mode='legacy'):
        """Initialize HDF5 writer and create file structure.

        Parameters
        ----------
        station_list : StationList
            List of stations whose responses will be written.
        num_samples : int
            Number of time samples (used only in legacy mode when
            tmin / tmax / dt are not supplied).
        tmin, tmax, dt : float, optional
            Time window parameters.  Required for progressive mode.
        writer_mode : str
            ``'legacy'`` or ``'progressive'``.
        """
        assert isinstance(station_list, StationList), \
            "HDF5StationListWriter.initialize - 'station_list' should be StationList"

        if self._filename is None or self._filename == "":
            self._filename = "case.hdf5"

        self._h5file  = h5py.File(self._filename, mode="w")
        self.nstations = station_list.nstations

        # Create top-level groups
        grp_data = self._h5file.create_group("/Data")
        self._h5file.create_group("/Metadata")

        # Geometry datasets -- size always known at init time
        grp_data.create_dataset("xyz",
                                (self.nstations, 3), dtype=np.double)
        grp_data.create_dataset("internal",
                                (self.nstations,), dtype=bool)
        grp_data.create_dataset("data_location",
                                data=np.arange(0, self.nstations,
                                               dtype=np.int32) * 3)

        if writer_mode == 'progressive':
            if tmin is None or tmax is None or dt is None:
                raise ValueError(
                    "Progressive mode requires tmin, tmax, and dt. "
                    "Example: initialize(receivers, nsamples, "
                    "tmin=0, tmax=100, dt=0.05, writer_mode='progressive')")

            self._progressive_mode = True
            self._dt     = dt
            self._tstart = tmin
            self._tend   = tmax
            self._t_final = np.arange(tmin, tmax, dt)
            num_samples_final = len(self._t_final)

            # Pre-allocate all signal datasets with the final known size.
            # Chunks of whole stations, about 64 KB each (see _chunk_rows): a
            # (3, nt) chunk per station puts hundreds of thousands of chunks in
            # the index and writes 5x slower. Readers see the same rows and values.
            chunk_rows = _chunk_rows(num_samples_final, self.nstations)
            for name in ('velocity', 'acceleration', 'displacement'):
                grp_data.create_dataset(
                    name,
                    (3 * self.nstations, num_samples_final),
                    dtype=np.double,
                    chunks=(chunk_rows, num_samples_final))

            grp_meta = self._h5file['Metadata']
            grp_meta.create_dataset("dt",     data=self._dt)
            grp_meta.create_dataset("tstart", data=self._tstart)
            grp_meta.create_dataset("tend",   data=self._tend)

            # Stations are buffered and written in blocks of contiguous rows:
            # one h5py write per dataset and one flush per block instead of
            # 11 writes and 1 flush per station. Block size from free RAM.
            self._block = _block_stations(num_samples_final, self.nstations)
            self._buf_idx = np.empty(self._block, dtype=np.int64)
            self._buf_xyz = np.empty((self._block, 3))
            self._buf_int = np.empty(self._block, dtype=bool)
            self._buf_vel = np.empty((self._block, 3, num_samples_final))
            self._nbuf = 0

        else:
            # Legacy mode: signal datasets are created in close().
            self._progressive_mode = False
            if tmin is not None and tmax is not None and dt is not None:
                self._axis = (tmin, tmax, dt)

    # -------------------------------------------------------------------------
    # write_metadata
    # -------------------------------------------------------------------------

    def write_metadata(self, metadata):
        """Write simulation metadata to /Metadata group."""
        assert self._h5file, \
            "HDF5StationListWriter.write_metadata - uninitialized HDF5 file"

        grp_metadata = self._h5file['Metadata']
        for key, value in metadata.items():
            # Guard against duplicate keys (e.g. when called twice in MPI)
            if key not in grp_metadata:
                grp_metadata.create_dataset(key, data=value)

    # -------------------------------------------------------------------------
    # write_station
    # -------------------------------------------------------------------------

    def write_station(self, station, index):
        """Write a single station result.

        In progressive mode the station is written to disk immediately and
        can be cleared from memory via ``station.clear_response()``.
        In legacy mode the data is stored in a dict and flushed at ``close()``.
        """
        assert self._h5file, \
            "HDF5StationListWriter.write_station - uninitialized HDF5 file"
        assert isinstance(station, Station), \
            "HDF5StationListWriter.write_station - 'station' should be Station"

        zz, ee, nn, t = station.get_response()

        if self._progressive_mode:
            self._buffer_station(index, station, zz, ee, nn, t)
        else:
            # Geometry written immediately; signals at close()
            self._h5file['Data/xyz'][index, :]      = station.x
            self._h5file['Data/internal'][index]    = station.is_internal
            # Accumulate in memory for legacy batch write at close()
            self._velocities[index] = (zz, ee, nn, t)
            self._tstart = min(t[0],  self._tstart)
            self._tend   = max(t[-1], self._tend)
            self._dt     = t[1] - t[0]

    # -------------------------------------------------------------------------
    # _write_station_progressive  (internal)
    # -------------------------------------------------------------------------

    def _buffer_station(self, index, station, zz, ee, nn, t):
        """Interpolate one station onto the output grid into the block buffer.

        The interpolated copy is owned by the buffer, so the caller may clear
        the station's response right after this call.
        """
        k = self._nbuf
        self._buf_idx[k] = index
        self._buf_xyz[k] = station.x
        self._buf_int[k] = station.is_internal
        tf = self._t_final
        if t.shape == tf.shape and np.array_equal(t, tf):   # already on the output grid (H9)
            self._buf_vel[k, 0] = ee; self._buf_vel[k, 1] = nn; self._buf_vel[k, 2] = zz
            self._nbuf += 1
            if self._nbuf == self._block:
                self._flush_block()
            return
        for c, y in enumerate((ee, nn, zz)):            # rows 3i, 3i+1, 3i+2 = E, N, Z
            # np.interp: same linear rule and end clamping as _interpolate (interp1d), without
            # building an interpolator object per component and station
            self._buf_vel[k, c] = np.interp(tf, t, y, left=y[0], right=y[-1])
        self._nbuf += 1
        if self._nbuf == self._block:
            self._flush_block()

    def _flush_block(self):
        """Write the buffered stations: one slice per dataset for every run of
        contiguous station indices, then one flush (crash safety per block)."""
        n = self._nbuf
        if n == 0:
            return
        idx = self._buf_idx[:n]
        order = np.argsort(idx, kind='stable')
        idx = idx[order]
        vel = self._buf_vel[:n][order]                   # (n, 3, nt)
        nt = vel.shape[2]
        acc, dis = _derive(vel.reshape(3 * n, nt), self._t_final, self._dt)
        acc = acc.reshape(n, 3, nt); dis = dis.reshape(n, 3, nt)
        xyz = self._buf_xyz[:n][order]; internal = self._buf_int[:n][order]
        d = self._h5file['Data']
        breaks = np.flatnonzero(np.diff(idx) != 1) + 1
        for a, b in zip(np.r_[0, breaks], np.r_[breaks, n]):
            i0, i1 = int(idx[a]), int(idx[b - 1]) + 1
            d['xyz'][i0:i1] = xyz[a:b]
            d['internal'][i0:i1] = internal[a:b]
            d['velocity'][3 * i0:3 * i1] = vel[a:b].reshape(-1, nt)
            d['acceleration'][3 * i0:3 * i1] = acc[a:b].reshape(-1, nt)
            d['displacement'][3 * i0:3 * i1] = dis[a:b].reshape(-1, nt)
        # progress marker: stations written so far (a count, not a row
        # position; see the class docstring)
        d.attrs['n_written'] = int(d.attrs.get('n_written', 0)) + n
        self._h5file.flush()
        self._nbuf = 0

    # -------------------------------------------------------------------------
    # close
    # -------------------------------------------------------------------------

    def close(self):
        """Finalize and close the HDF5 file.

        Progressive mode: file is already fully written -- just close it.
        Legacy mode: build the common time grid, interpolate/integrate all
        accumulated station responses and write them in one pass.
        """
        assert self._h5file, \
            "HDF5StationListWriter.close - uninitialized HDF5 file"

        if self._progressive_mode:
            self._flush_block()                          # last, partial block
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

        grp_data = self._h5file['Data']
        for name in ('velocity', 'acceleration', 'displacement'):
            grp_data.create_dataset(
                name,
                (3 * self.nstations, num_samples),
                dtype=np.double,
                chunks=(3, num_samples))

        grp_meta = self._h5file['Metadata']
        if 'dt'     not in grp_meta: grp_meta.create_dataset("dt",     data=self._dt)
        if 'tstart' not in grp_meta: grp_meta.create_dataset("tstart", data=self._tstart)
        if 'tend'   not in grp_meta: grp_meta.create_dataset("tend",   data=self._tend)

        for index, (zz, ee, nn, t) in self._velocities.items():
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

            row = 3 * index
            self._h5file['Data/velocity'][row,     :] = ve
            self._h5file['Data/velocity'][row + 1, :] = vn
            self._h5file['Data/velocity'][row + 2, :] = vz
            self._h5file['Data/acceleration'][row,     :] = ae
            self._h5file['Data/acceleration'][row + 1, :] = an
            self._h5file['Data/acceleration'][row + 2, :] = az
            self._h5file['Data/displacement'][row,     :] = de
            self._h5file['Data/displacement'][row + 1, :] = dn
            self._h5file['Data/displacement'][row + 2, :] = dz

        self._h5file.close()


StationListWriter.register(HDF5StationListWriter)
