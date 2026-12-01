# PASS / FAIL table of the validation cases from the files written by run_case.py.
#
#   python validation/report.py [--tier fast|all] [--csv path]      # exit code 1 on any FAIL or NOT RUN
#
# SKIP: the reference is not present, the engine is not run for that case, or run_inter lacks the option.

import csv
import inspect
import os
import sys

os.environ.setdefault("SHAKERMAKER_NO_BANNER", "1")

from compare import OUTPUT, check, load_config, metrics_interp, metrics_sw4, skip_reason


def run_inter_parameters():
    from shakermaker.shakermaker import ShakerMaker
    return inspect.signature(ShakerMaker.run_inter).parameters


def evaluate(config, name, engine, parameters):
    case, engine_config = config["cases"][name], config["engines"][engine]
    reason = skip_reason(case)
    if reason:
        return dict(status="SKIP", note=reason)
    if engine in case.get("skip", {}):
        return dict(status="SKIP", note=case["skip"][engine])
    need = engine_config.get("needs_parameter")
    if need and need not in parameters:
        return dict(status="SKIP", note=f"run_inter has no '{need}' parameter")
    if not os.path.exists(os.path.join(OUTPUT, f"{name}_{engine}.npz")):
        notrun = os.path.join(OUTPUT, f"{name}_{engine}.notrun.txt")
        return dict(status="NOT RUN", note=open(notrun).read().strip() if os.path.exists(notrun) else "no output file")
    metrics = metrics_sw4(config, name, case, engine) if case["kind"] == "sw4" else metrics_interp(name, case, engine)
    thresholds = {**case.get("thresholds", {}), **case.get("thresholds_engine", {}).get(engine, {})}
    if engine in ("run", "run_cut"):        # the references have no comparison with themselves: those thresholds do not apply
        thresholds = {k: v for k, v in thresholds.items() if k not in ("drm_layer_nrms_max", "exact_max_rel", "run_max_rel")}
    failed = check(metrics, thresholds)
    status = "FAIL" if failed else ("REF" if case["kind"] == "interp" and engine in ("run", "run_cut") else "PASS")   # REF: the reference itself
    return dict(metrics, status=status, note="; ".join(failed))


def fmt(row, key, spec):
    return format(row[key], spec) if key in row else "-"


def main(argv):
    tier = argv[argv.index("--tier") + 1] if "--tier" in argv else "all"
    csv_path = argv[argv.index("--csv") + 1] if "--csv" in argv else os.path.join(OUTPUT, "validation_report.csv")
    config = load_config()
    parameters = run_inter_parameters()
    rows = []
    for name, case in config["cases"].items():
        if tier != "all" and case["tier"] != tier:
            continue
        for engine in case["engines"]:
            rows.append(dict(case=name, engine=engine, **evaluate(config, name, engine, parameters)))
    for name, note in dict.fromkeys((r["case"], r["note"]) for r in rows
                                    if r["status"] == "SKIP" and (r["note"] == "reference not present" or r["note"].endswith(" not set"))):
        print(f"SKIP {name}: {note}")
    print(f"{'case':32s} {'engine':24s} {'n':>3s} {'cc med':>7s} {'cc min':>7s} {'peak':>6s} {'lag':>4s} {'drm':>6s} "
          f"{'vs exact':>9s} {'vs run':>9s} {'wall s':>7s}  status")
    for r in rows:
        print(f"{r['case']:32s} {r['engine']:24s} {fmt(r, 'n', '3d'):>3s} {fmt(r, 'cc_med', '7.3f'):>7s} {fmt(r, 'cc_min', '7.3f'):>7s} "
              f"{fmt(r, 'peak_med', '6.2f'):>6s} {fmt(r, 'lag_med', '4.0f'):>4s} {fmt(r, 'drm_nrms', '6.3f'):>6s} "
              f"{fmt(r, 'exact_max', '9.2e'):>9s} {fmt(r, 'run_max', '9.2e'):>9s} {fmt(r, 'wall_s', '7.0f'):>7s}  {r['status']}"
              + (f"  ({r['note']})" if r.get("note") else ""))
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fields = ["case", "engine", "status", "note", "n", "n_excluded", "cc_med", "cc_min", "peak_med", "lag_med", "nrms_med",
              "drm_nrms", "exact_med", "exact_max", "run_med", "run_max", "uncut_med", "uncut_max", "wall_s"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    count = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "REF", "FAIL", "NOT RUN", "SKIP")}
    print("\n" + "  ".join(f"{k} {v}" for k, v in count.items()))
    return 1 if count["FAIL"] or count["NOT RUN"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
