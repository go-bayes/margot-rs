#!/usr/bin/env python3
"""Run a command in its own process group and measure wall time plus summed peak RSS."""
import json
import subprocess
import sys
import time


def group_and_tree_rss_kb(root_pid: int) -> int:
    """Sum RSS (in KiB) of root_pid, its descendants, and all processes in its process group."""
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,pgid=,rss="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return 0
    children = {}
    rss = {}
    in_pgid = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            pid, ppid, pgid, mem = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            continue
        rss[pid] = mem
        children.setdefault(ppid, []).append(pid)
        if pgid == root_pid:
            in_pgid.add(pid)

    matched = set(in_pgid)
    stack = [root_pid]
    while stack:
        p = stack.pop()
        if p in matched:
            pass
        matched.add(p)
        for ch in children.get(p, []):
            if ch not in matched:
                stack.append(ch)
    return sum(rss.get(p, 0) for p in matched)


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] != "--out":
        sys.stderr.write("usage: measure_rss.py --out <metrics.json> -- <cmd...>\n")
        return 2
    out_path = sys.argv[2]
    idx = 3
    if idx < len(sys.argv) and sys.argv[idx] == "--":
        idx += 1
    cmd = sys.argv[idx:]
    if not cmd:
        sys.stderr.write("missing command\n")
        return 2

    t0 = time.perf_counter()
    # start_new_session=True gives child its own pgid == proc.pid so reparented
    # R parallelly/PSOCK workers (ppid == 1) remain accounted for cleanly.
    proc = subprocess.Popen(cmd, start_new_session=True)
    peak_kb = 0
    samples = 0
    while proc.poll() is None:
        cur = group_and_tree_rss_kb(proc.pid)
        if cur > peak_kb:
            peak_kb = cur
        samples += 1
        time.sleep(0.05)
    rc = proc.wait()
    wall = time.perf_counter() - t0
    with open(out_path, "w") as f:
        json.dump(
            {
                "returncode": rc,
                "wall_seconds": round(wall, 4),
                "peak_tree_rss_mib": round(peak_kb / 1024.0, 2),
                "samples": samples,
            },
            f,
            indent=2,
        )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
