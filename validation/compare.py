# Metrics and thresholds of the validation cases (thresholds live in cases.toml).
#
# kind "sw4": ShakerMaker against the stored SW4 solution in a band (SW4 records velocity; Gaussian(derivative=False)
#   makes the ShakerMaker output its time integral, so the SW4 velocity is integrated, no baseline correction; one
#   ShakerMaker moment unit is 1e15 N m, so amplitudes are compared with no fitted factor). Per receiver and
#   component: correlation with the best lag within max_lag_s, peak ratio; per receiver: first-arrival lag in
#   samples (first sample above onset_fraction of the band-passed 3-component peak); median over the scored
#   receivers. DRM layer difference: normalised RMS of (outer - inner) of the engine against the same difference of
#   the exact engine, low-passed at the top of the band, median over the face pairs and components.
# kind "interp": max |difference| / peak per trace after a brick-wall low-pass at band_hz, against the exact-shift reference of
#   the variant and against run; median and maximum over the traces.

import csv
import os
import re

import numpy as np
from scipy.signal import butter, sosfiltfilt

try:
    import tomllib
except ImportError:                      # Python 3.10
    import tomli as tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTPUT = os.path.join(HERE, "_output")
DRM_PAIRS = [(f"drm_face_{s}_out", f"drm_face_{s}_in") for s in "nsew"] + [("drm_col_z0550", "drm_col_z0500")]


def load_config():
    with open(os.path.join(HERE, "cases.toml"), "rb") as f:
        return tomllib.load(f)


def absolute(path):
    return path if path is None or os.path.isabs(path) else os.path.join(ROOT, path)


def case_files(case):
    """Absolute paths of the reference, the receivers file and the fault file of a case."""
    data = case.get("data")
    reference = case.get("reference") or os.path.join(data, "sw4", f"{case.get('medium')}_{case.get('source')}.npz")
    receivers = case.get("receivers") or os.path.join(data, f"receivers_{case.get('medium')}.csv")
    fault = os.path.join(data, f"fault_{case.get('medium')}.csv") if data else None
    return absolute(reference), absolute(receivers), absolute(fault)


def reference_present(case):
    return case["kind"] == "interp" or os.path.exists(case_files(case)[0])


def skip_reason(case):
    """Why a case is not run on this machine, or None: reference file missing, or its rupture file not given."""
    if not reference_present(case):
        return "reference not present"
    if case.get("rupture_env") and not os.environ.get(case["rupture_env"]):
        return f"{case['rupture_env']} not set"
    return None


def case_tmax(config, case):
    """Length of the compared window: the case's own `tmax`, else the medium's, else 15 s."""
    return case.get("tmax", config["media"][case["medium"]]["tmax"] if "medium" in case else 15.0)


def selected_receivers(case):
    pattern = re.compile(case["select"])
    return [r for r in csv.DictReader(open(case_files(case)[1])) if pattern.search(r["name"])]


def on_grid(t, zen, dt, tmax):
    grid = np.arange(0.0, tmax, dt)
    return np.array([[np.interp(grid, t, c, left=0.0, right=c[-1]) for c in r] for r in zen.astype(float)])


def load_sw4(path, names, dt, tmax):
    d = np.load(path)
    t, v = d["t"], d["vel"].astype(float)                    # (receivers, 3, samples): north, east, down
    u = np.concatenate([np.zeros(v.shape[:2] + (1,)), np.cumsum(0.5 * (v[..., 1:] + v[..., :-1]) * np.diff(t), axis=-1)], axis=-1)
    pick = [list(d["names"]).index(n) for n in names]
    return on_grid(t, np.stack([u[:, 2], u[:, 1], u[:, 0]], axis=1)[pick], dt, tmax)       # z (down), e, n


def load_sm(path, names, dt, tmax):
    d = np.load(path)
    pick = [list(d["names"]).index(n) for n in names]
    return on_grid(d["t"], d["zen"][pick], dt, tmax), float(d["wall_s"]) if "wall_s" in d else float("nan")


def band(x, fmin, fmax, dt):
    return sosfiltfilt(butter(4, [fmin, fmax], btype="band", fs=1 / dt, output="sos"), x, axis=-1)


def lowpass(x, fmax, dt, order=4):
    return sosfiltfilt(butter(order, fmax, btype="low", fs=1 / dt, output="sos"), x, axis=-1)


def brickwall(x, fmax, dt):
    spectrum = np.fft.rfft(x, axis=-1)
    spectrum[..., np.fft.rfftfreq(x.shape[-1], dt) > fmax] = 0.0
    return np.fft.irfft(spectrum, n=x.shape[-1], axis=-1)


def best_lag_cc(a, b, dt, max_lag_s):
    best = (-2.0, 0)
    for k in range(-int(max_lag_s / dt), int(max_lag_s / dt) + 1):
        x, y = (a[k:], b[:len(b) - k]) if k >= 0 else (a[:k], b[-k:])
        c = np.corrcoef(x, y)[0, 1]
        if c > best[0]:
            best = (c, k)
    return best[0], best[1] * dt


def onset(trace, fraction):
    norm = np.linalg.norm(trace, axis=0)
    return int(np.argmax(norm >= fraction * norm.max()))


def source_depth_km(config, case):
    return config["media"][case["medium"]]["source_depth_km"].get(case["source"]) if case.get("medium") else None


def metrics_sw4(config, name, case, engine):
    settings = config["compare"]
    dt, tmax = settings["dt"], case_tmax(config, case)
    path = os.path.join(OUTPUT, f"{name}_{engine}.npz")
    names = [str(n) for n in np.load(path)["names"]]
    sm, wall = load_sm(path, names, dt, tmax)
    ref = load_sw4(case_files(case)[0], names, dt, tmax)
    depth = {r["name"]: float(r["depth_km"]) for r in selected_receivers(case)}
    z_source = source_depth_km(config, case)
    scored = [i for i, n in enumerate(names) if z_source is None or abs(depth[n] - z_source) >= case.get("min_dz_km", 0.0)]
    fmin, fmax = case["band"]
    a, b = band(ref, fmin, fmax, dt), band(sm, fmin, fmax, dt)
    cc, peak, lag, nrms = [], [], [], []
    for i in scored:
        energy = np.linalg.norm(a[i], axis=-1)
        for k in range(3):
            if energy[k] < settings["nodal_fraction"] * energy.max():
                continue                                    # nodal component, no signal in SW4
            cc.append(best_lag_cc(a[i, k], b[i, k], dt, settings["max_lag_s"])[0])
            peak.append(np.abs(b[i, k]).max() / np.abs(a[i, k]).max())
            nrms.append(np.linalg.norm(b[i, k] - a[i, k]) / np.linalg.norm(a[i, k]))
        lag.append(abs(onset(b[i], settings["onset_fraction"]) - onset(a[i], settings["onset_fraction"])))
    out = dict(n=len(scored), n_excluded=len(names) - len(scored), cc_med=np.median(cc), cc_min=np.min(cc),
               peak_med=np.median(peak), lag_med=np.median(lag), nrms_med=np.median(nrms), wall_s=wall)
    # DRM layers: engine against the exact engine (the stored one, or run of the same case)
    exact_path = absolute(case["exact"]) if "exact" in case else os.path.join(OUTPUT, f"{name}_run.npz")
    pairs = [p for p in DRM_PAIRS if p[0] in names and p[1] in names]
    if pairs and os.path.exists(exact_path) and engine != "run":
        exact, _ = load_sm(exact_path, names, dt, tmax)
        r, s = lowpass(exact, fmax, dt), lowpass(sm, fmax, dt)
        drm = []
        for o, inner in pairs:
            io, ii = names.index(o), names.index(inner)
            for k in range(3):
                dr, ds = r[io, k] - r[ii, k], s[io, k] - s[ii, k]
                drm.append(np.linalg.norm(ds - dr) / np.linalg.norm(dr))
        out["drm_nrms"] = np.median(drm)
    return out


def metrics_interp(name, case, engine):
    dt, fmax = case["dt"], case["band_hz"]
    d = np.load(os.path.join(OUTPUT, f"{name}_{engine}.npz"))
    out = dict(n=d["zen"].shape[0], wall_s=float(d["wall_s"]))
    run_path = os.path.join(OUTPUT, f"{name}_run.npz")
    cut_path = os.path.join(OUTPUT, f"{name}_run_cut.npz")        # run() with the same FK cut, when the case runs it
    sm = brickwall(d["zen"], fmax, dt)
    peak_all = np.abs(sm).max()

    def worst(ref):
        ref = brickwall(ref, fmax, dt)
        rel = np.array([np.abs(sm[i] - ref[i]).max() / np.abs(ref[i]).max() for i in range(len(ref))
                        if np.abs(ref[i]).max() > 1e-3 * peak_all])           # traces with signal
        return np.median(rel), rel.max()

    if "exact" in d:
        out["exact_med"], out["exact_max"] = worst(d["exact"])
    if engine not in ("run", "run_cut"):
        if os.path.exists(cut_path):
            out["run_med"], out["run_max"] = worst(np.load(cut_path)["zen"])
            if os.path.exists(run_path):
                out["uncut_med"], out["uncut_max"] = worst(np.load(run_path)["zen"])
        elif os.path.exists(run_path):
            out["run_med"], out["run_max"] = worst(np.load(run_path)["zen"])
    return out


def check(metrics, thresholds):
    """Failed criteria of a metrics dict. A configured threshold whose metric is missing fails: a check never passes by omission."""
    rules = [("cc_med", "cc_min", ">="), ("peak_med", "peak_min", ">="), ("peak_med", "peak_max", "<="),
             ("lag_med", "lag_max_samples", "<="), ("drm_nrms", "drm_layer_nrms_max", "<="),
             ("exact_max", "exact_max_rel", "<="), ("run_max", "run_max_rel", "<=")]
    failed = []
    for metric, key, op in rules:
        if key not in thresholds:
            continue
        if metric not in metrics:
            failed.append(f"{metric} missing (threshold {key})")
            continue
        ok = metrics[metric] >= thresholds[key] if op == ">=" else metrics[metric] <= thresholds[key]
        if not ok:
            failed.append(f"{metric} {metrics[metric]:.4g} {'<' if op == '>=' else '>'} {thresholds[key]:g}")
    return failed
