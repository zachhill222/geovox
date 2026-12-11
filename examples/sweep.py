#!/usr/bin/env python3
"""
Parameter sweep driver for the GeoVox convergence tests.

Runs the solver once per configuration (serially -- the solver's own thread
pools default to full hardware concurrency, so concurrent jobs would
oversubscribe and distort every timing recorded), then merges the per-run
tables into one.

All output goes to ./sweep_results/run_<timestamp>/ :

    results.tsv          merged table (all runs, union of columns)
    summary.txt          what was run, what succeeded, how long it took
    runs/<name>/         per-run directory
        <name>.tsv       that run's own table
        <name>.out       its stdout
        <name>.err       its stderr
        *.vtk            solution files, if -S/-SALL was requested

Merging unions the columns in first-seen order and fills gaps with "NA", so a
run that failed partway (recording a row with no err.* columns) merges without
silently shifting anything. Every row already carries its study-identity
columns, so the merged table is self-describing.

Usage:
    ./sweep.py                      # run the grid below
    ./sweep.py --save-final         # also write the finest-level .vtk per run
    ./sweep.py --save-all           # ... every level
    ./sweep.py --dry-run            # print the commands only
"""

import argparse
import csv
import datetime
import itertools
import os
import platform
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Sweep definition
#
# BINARIES: compile-time variants (the dof handler is a template parameter, so
#   qh/th must be separate executables). The 'handler' column in the output
#   keeps them distinguishable after merging.
#
# GRID: runtime flags, swept as a full cross product. Keys are the solver's own
#   CLI flags, so adding a swept parameter is one entry here.
# ---------------------------------------------------------------------------
BINARIES = [
    "./poisson",
    # "./poisson_th",
]

GRID = {
    "-EPS": [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0],
    "-ID":  [1],
    "-NR":  [6],
}


def sanitize(text):
    """Make a string safe for a path component."""
    return "".join(c if (c.isalnum() or c in "._-") else "_" for c in str(text))


def run_name(index, binary, params, multi_binary):
    """A readable, unique name encoding the configuration (also the -name arg)."""
    parts = [f"{index:03d}"]
    if multi_binary:
        parts.append(sanitize(Path(binary).stem))
    for flag, value in params.items():
        parts.append(f"{sanitize(flag.lstrip('-'))}{sanitize(value)}")
    return "_".join(parts)


def build_runs(binaries, grid):
    """Expand the cross product into (index, binary, {flag: value}, name)."""
    keys = list(grid)
    combos = [
        (binary, dict(zip(keys, combo)))
        for binary in binaries
        for combo in itertools.product(*(grid[k] for k in keys))
    ]
    multi = len(binaries) > 1
    return [
        (i, b, p, run_name(i, b, p, multi))
        for i, (b, p) in enumerate(combos)
    ]


def run_one(binary, params, name, run_dir, extra_flags, env, dry_run):
    """Run one configuration in its own directory.

    stdout and stderr are captured to separate files: the solver's data rows
    and timers go to stdout, while GUTIL_ERROR/GUTIL_LOG diagnostics go to
    stderr, so keeping them apart makes a non-empty .err file a direct signal
    that something was reported -- even on a run that exited 0.

    Returns (rc, tsv_path, out_path, err_path, cmd).
    """
    cmd = [os.path.abspath(binary), "-name", name]
    for flag, value in params.items():
        cmd += [flag, str(value)]
    cmd += extra_flags

    tsv_path = run_dir / f"{name}.tsv"
    out_path = run_dir / f"{name}.out"
    err_path = run_dir / f"{name}.err"

    if dry_run:
        return 0, tsv_path, out_path, err_path, cmd

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as out, open(err_path, "w") as err:
        # cwd=run_dir: the solver writes <test_name>.tsv and *.vtk into the cwd
        proc = subprocess.run(cmd, cwd=run_dir, env=env,
                              stdout=out, stderr=err, text=True)
    return proc.returncode, tsv_path, out_path, err_path, cmd


def read_tsv(path):
    """Read a tsv into (columns, rows-as-dicts). Missing/empty -> ([], [])."""
    if not path.exists() or path.stat().st_size == 0:
        return [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = [dict(r) for r in reader]
        return list(reader.fieldnames or []), rows


def merge_tables(tables, out_path):
    """Concatenate (columns, rows) pairs, unioning columns in first-seen order."""
    columns = []
    for cols, _ in tables:
        for c in cols:
            if c not in columns:
                columns.append(c)

    n_rows = 0
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t",
                                restval="NA", extrasaction="ignore")
        writer.writeheader()
        for _, rows in tables:
            for row in rows:
                writer.writerow(row)
                n_rows += 1
    return columns, n_rows


def write_summary(path, info, records):
    """Human-readable record of the sweep, written alongside the results."""
    ok = [r for r in records if r["status"] == "ok"]
    bad = [r for r in records if r["status"] != "ok"]

    with open(path, "w") as f:
        f.write("=" * 72 + "\n")
        f.write("GeoVox parameter sweep\n")
        f.write("=" * 72 + "\n\n")

        f.write(f"started      : {info['started']}\n")
        f.write(f"finished     : {info['finished']}\n")
        f.write(f"wall time    : {info['wall']:.1f} s\n")
        f.write(f"host         : {info['host']} ({info['platform']})\n")
        f.write(f"invoked as   : {info['argv']}\n")
        f.write(f"run directory: {info['run_dir']}\n")
        if info["omp_threads"] is not None:
            f.write(f"OMP_NUM_THREADS: {info['omp_threads']}\n")
        if info["extra_flags"]:
            f.write(f"extra flags  : {' '.join(info['extra_flags'])}\n")
        f.write("\n")

        f.write("-" * 72 + "\n")
        f.write("Sweep definition\n")
        f.write("-" * 72 + "\n")
        f.write(f"binaries: {', '.join(info['binaries'])}\n")
        for flag, values in info["grid"].items():
            f.write(f"  {flag:<8} {values}\n")
        f.write(f"total configurations: {len(records)}\n\n")

        f.write("-" * 72 + "\n")
        f.write("Runs\n")
        f.write("-" * 72 + "\n")
        f.write(f"{'name':<34} {'status':<10} {'rows':>5} {'time (s)':>9} {'stderr':>8}\n")
        for r in records:
            t = f"{r['elapsed']:.1f}" if r["elapsed"] is not None else "-"
            rows = r["rows"] if r["rows"] is not None else "-"
            se = f"{r['stderr_bytes']}B" if r["stderr_bytes"] else "-"
            f.write(f"{r['name']:<34} {r['status']:<10} {rows:>5} {t:>9} {se:>8}\n")
        f.write("\n")

        noisy = [r for r in records if r["stderr_bytes"]]
        if noisy:
            f.write("runs that wrote to stderr (warnings/errors, even if they exited 0):\n")
            for r in noisy:
                f.write(f"  {r['name']}  ({r['stderr_bytes']} bytes)  {r['err'].name}\n")
            f.write("\n")

        f.write("-" * 72 + "\n")
        f.write("Result\n")
        f.write("-" * 72 + "\n")
        f.write(f"succeeded: {len(ok)} / {len(records)}\n")
        if bad:
            f.write(f"failed   : {len(bad)}\n")
            for r in bad:
                f.write(f"  {r['name']}  ({r['status']})\n")
                f.write(f"    stdout: {r['out']}\n")
                f.write(f"    stderr: {r['err']}\n")
        if info["merged_rows"] is not None:
            f.write(f"merged   : {info['merged_rows']} rows x "
                    f"{len(info['merged_columns'])} columns -> {info['merged_path'].name}\n")
            f.write("columns  :\n")
            for c in info["merged_columns"]:
                f.write(f"  {c}\n")
        else:
            f.write("merged   : no data\n")
        f.write("\n")

        f.write("-" * 72 + "\n")
        f.write("Commands\n")
        f.write("-" * 72 + "\n")
        for r in records:
            f.write(f"{r['name']}:\n  {shlex.join(r['cmd'])}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="sweep_results",
                    help="base directory for sweep output (default: ./sweep_results)")
    ap.add_argument("--tag", default=None,
                    help="append a label to the run directory name")
    save = ap.add_mutually_exclusive_group()
    save.add_argument("--save-final", action="store_true",
                      help="pass -S: write the finest-level .vtk for each run")
    save.add_argument("--save-all", action="store_true",
                      help="pass -SALL: write a .vtk for every refinement level")
    ap.add_argument("--threads", type=int, default=None,
                    help="OMP_NUM_THREADS for the solver runs (default: inherit)")
    ap.add_argument("--continue-on-error", action="store_true",
                    help="keep going after a run fails (default: stop)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands without running them")
    args = ap.parse_args(argv)

    runs = build_runs(BINARIES, GRID)
    multi_binary = len(BINARIES) > 1

    extra_flags = []
    if args.save_all:
        extra_flags.append("-SALL")
    elif args.save_final:
        extra_flags.append("-S")

    if args.dry_run:
        print(f"{len(runs)} configurations:\n")
        for i, binary, params, name in runs:
            cmd = [binary, "-name", name]
            for flag, value in params.items():
                cmd += [flag, str(value)]
            cmd += extra_flags
            print("  " + shlex.join(cmd))
        return 0

    # fail before creating anything if a binary is missing
    for binary in BINARIES:
        if not Path(binary).is_file():
            sys.exit(f"binary not found: {binary} (build it first)")

    started = datetime.datetime.now()
    stamp = started.strftime("%Y%m%d_%H%M%S")
    if args.tag:
        stamp += "_" + sanitize(args.tag)
    run_root = Path(args.outdir) / f"run_{stamp}"
    runs_dir = run_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=False)

    # explicit env rather than mutating os.environ, so the override is scoped
    # to the solver runs and visible at the call site
    env = None
    if args.threads is not None:
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(args.threads)

    print(f"{len(runs)} runs -> {run_root}\n")

    tables  = []
    records = []
    t_start = time.time()

    for i, binary, params, name in runs:
        label = " ".join(f"{k}={v}" for k, v in params.items())
        if multi_binary:
            label = f"{Path(binary).name} " + label
        print(f"[{i+1}/{len(runs)}] {label}", flush=True)

        run_dir = runs_dir / name
        t0 = time.time()
        rc, tsv_path, out_path, err_path, cmd = run_one(
            binary, params, name, run_dir, extra_flags, env, dry_run=False)
        elapsed = time.time() - t0

        stderr_bytes = err_path.stat().st_size if err_path.exists() else 0
        record = {"name": name, "cmd": cmd, "elapsed": elapsed,
                  "rows": None, "out": out_path, "err": err_path,
                  "stderr_bytes": stderr_bytes, "status": "ok"}

        if rc != 0:
            record["status"] = f"exit {rc}"
            print(f"    FAILED (exit {rc}) -- see {err_path if stderr_bytes else out_path}")
        else:
            cols, rows = read_tsv(tsv_path)
            if not rows:
                record["status"] = "no rows"
                print(f"    no data rows -- see {err_path if stderr_bytes else out_path}")
            else:
                tables.append((cols, rows))
                record["rows"] = len(rows)
                note = f", stderr {stderr_bytes}B" if stderr_bytes else ""
                print(f"    {len(rows)} rows, {elapsed:.1f}s{note}")

        records.append(record)
        if record["status"] != "ok" and not args.continue_on_error:
            print("    stopping (use --continue-on-error to keep going)")
            break

    merged_path = run_root / "results.tsv"
    merged_columns, merged_rows = ([], None)
    if tables:
        merged_columns, merged_rows = merge_tables(tables, merged_path)
        print(f"\nwrote {merged_rows} rows x {len(merged_columns)} columns to {merged_path}")
    else:
        print("\nno results to merge")

    wall = time.time() - t_start
    info = {
        "started": started.isoformat(timespec="seconds"),
        "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        "wall": wall,
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "argv": shlex.join(sys.argv),
        "run_dir": run_root.resolve(),
        "omp_threads": args.threads,
        "extra_flags": extra_flags,
        "binaries": BINARIES,
        "grid": GRID,
        "merged_path": merged_path,
        "merged_rows": merged_rows,
        "merged_columns": merged_columns,
    }
    summary_path = run_root / "summary.txt"
    write_summary(summary_path, info, records)
    print(f"summary written to {summary_path}")

    failures = [r for r in records if r["status"] != "ok"]
    if failures:
        print(f"\n{len(failures)} failed run(s):")
        for r in failures:
            where = r["err"] if r["stderr_bytes"] else r["out"]
            print(f"  {r['name']}  ({r['status']})  see: {where}")

    print(f"total wall time: {wall:.1f}s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())