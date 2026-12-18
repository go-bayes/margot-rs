#!/usr/bin/env python3
"""Run a command in its own process group and measure wall time plus summed peak RSS."""
import json
import subprocess
import sys
import time
from typing import Optional


def group_and_tree_rss_kb(root_pid: int) -> Optional[int]:
    """Sum RSS (in KiB) of root_pid, all descendants, and all processes in its process group.

    Returns None when ps polling fails so callers never treat failed polls as 0 MiB.
    """
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid=,ppid=,pgid=,rss="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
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

    # Keep traversal state (visited) separate from process-group membership (in_pgid)
    # so children of already-matched processes are always traversed, then deduplicate PIDs.
    visited = set()
    stack = [root_pid] + list(in_pgid)
    while stack:
        p = stack.pop()
        if p in visited:
            continue
        visited.add(p)
        for ch in children.get(p, []):
            if ch not in visited:
                stack.append(ch)
    matched = visited | in_pgid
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
    poll_attempts = 0
    successful_samples = 0
    while proc.poll() is None:
        poll_attempts += 1
        cur = group_and_tree_rss_kb(proc.pid)
        if cur is not None:
            successful_samples += 1
            if cur > peak_kb:
                peak_kb = cur
        time.sleep(0.05)
    rc = proc.wait()
    wall = time.perf_counter() - t0
    measurement_ok = successful_samples > 0
    with open(out_path, "w") as f:
        json.dump(
            {
                "returncode": rc,
                "wall_seconds": round(wall, 4),
                "peak_tree_rss_mib": round(peak_kb / 1024.0, 2) if measurement_ok else None,
                "poll_attempts": poll_attempts,
                "samples": successful_samples,
                "measurement_ok": measurement_ok,
            },
            f,
            indent=2,
        )
    if not measurement_ok:
        sys.stderr.write("measure_rss.py: no RSS poll succeeded; refusing to report 0 MiB\n")
        return rc if rc != 0 else 3
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
