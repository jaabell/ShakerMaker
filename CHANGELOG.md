# Changelog

## Unreleased

### Changed (run_inter, results change)
- `freq_cut` defaults to `2.5 * f_err` (was no cut); a value below `2 * f_err` prints one warning with the measured
  leak. `freq_cut=0` keeps the uncut run. The old recommendation, 1.25 times the band, leaks about 1e-2 of the peak
  into the band on the V7 box; 2.5 times leaks 4e-3 and 5 times 5e-4.
- `eps_v` defaults to `1e-3` (was `1e-2`).
- `Discrete` includes the end point of its function: the sampled STF reaches the last sample instead of stopping one
  sample short. This is a bug fix and changes `run()` outputs for STFs whose last sample was not zero.
- Stage 2 with `stage2='time'` samples the STF and the time grid with `dt`, as the frequency path does.

### Changed (STF sampling)
- `run()`, `stage2='time'` and `stage2='freq'` resample the source time function with one function, `resample_stf`; The helper changes no number;
  V7 against `run()` with the same cut is below 1e-3 on both Stage 2 paths because of the `Discrete` end-point fix (frequency path
  was 3.4e-3). The validation V7 now compares with `run_cut`, `run()` with the same FK cut.

### Added (run_inter)
- `on_unresolved='raise'` (default) or `'warn'`: distance cells that miss `eps_v` at `dh_min` with a largest value error
  above 10 % raise `ValueError` after Stage 1; the warning is also the last line of `run_inter`.
- `unresolved_cells` and `unresolved_max_error` in the Stage 1 perf JSON.
- The database stores `nfft` and `tb`; Stage 2 (`time` and `freq`) raises `ValueError` when `dt`, `nfft` or `tb` differ
  from the database or `tmax` is longer than the database's.
