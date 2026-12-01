"""Collect one GPU fixture in Nsight Systems and audit the SQLite activity records."""
import os
import re
import shutil
import sqlite3
import subprocess


def profile_fixture(runner, hal, shares, prefix):
    nsys = os.environ.get("NSYS") or shutil.which("nsys")
    if not nsys:
        raise RuntimeError("set NSYS to the Nsight Systems executable")
    command = [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
               "--output", prefix, runner, hal, shares]
    output = subprocess.check_output(command, text=True)
    prefix.with_suffix(".log").write_text(output)
    report = prefix.with_suffix(".nsys-rep")
    subprocess.run([nsys, "export", "--type=sqlite", "--output",
                    prefix.with_suffix(".sqlite"), report], stdout=subprocess.DEVNULL, check=True)
    return "\n".join(line for line in output.splitlines() if line.startswith("msg="))


def verify_activity(test, prefix, messages, *, recipient_bytes=None, party_pids=None):
    with sqlite3.connect(prefix.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        # CUPTI memory-copy kinds 1, 2 and 10 are HtoD, DtoH and PtoP.
        p2p_count, = db.execute(
            "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 10").fetchone()
        test.assertEqual(p2p_count, len(messages), "missing or unaccounted peer copy")
        # NVTX scopes the issuing host thread's runtime call. The GPU activity
        # can finish outside that scope. Correlation IDs are process-local;
        # the low 24 bits of a Nsight globalTid identify the thread.
        rows = db.execute("""
            SELECT n.text, m.srcDeviceId, m.dstDeviceId, m.bytes, m.correlationId
            FROM NVTX_EVENTS n
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.globalTid = n.globalTid
                AND r.start >= n.start AND r.end <= n.end
            JOIN StringIds s ON s.id = r.nameId
            JOIN CUPTI_ACTIVITY_KIND_MEMCPY m ON m.correlationId = r.correlationId
                AND m.globalPid = (r.globalTid & ~0xffffff)
            WHERE n.text LIKE 'aby3.msg=%' AND s.value LIKE 'cudaMemcpyPeerAsync%'
                AND m.copyKind = 10
            ORDER BY CAST(substr(n.text, 10) AS INTEGER)
        """).fetchall()
        activity = [(int(re.fullmatch(r"aby3.msg=(\d+)", label)[1]), src + 1, dst + 1, size)
                    for label, src, dst, size, _ in rows]
        test.assertEqual(activity, messages)
        host_io = db.execute("""
            SELECT copyKind, COUNT(*), SUM(bytes) FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind IN (1, 2) GROUP BY copyKind ORDER BY copyKind
        """).fetchall()

        if party_pids is not None:
            workers = db.execute("""
                SELECT DISTINCT ((globalPid >> 24) & 0xffffff), deviceId
                FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY deviceId
            """).fetchall()
            test.assertEqual(workers, [(pid, gpu) for gpu, pid in enumerate(party_pids)])
        if recipient_bytes is not None:
            readbacks = db.execute(
                "SELECT deviceId, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=2"
            ).fetchall()
            test.assertEqual(readbacks, [(1, recipient_bytes)], "expected only P2 result readback")

    lines = [f"msg={msg} GPU{src-1}->GPU{dst-1} bytes={n} correlation={row[-1]}"
             for (msg, src, dst, n), row in zip(activity, rows)]
    for kind, count, size in host_io:
        direction = {1: "HtoD", 2: "DtoH"}[kind]
        lines.append(f"{direction} copies={count} bytes={size}")
    summary = "\n".join(lines) + "\n"
    print(summary, end="")
    prefix.with_suffix(".activity.txt").write_text(summary)
