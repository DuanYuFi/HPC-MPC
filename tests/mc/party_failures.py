"""Exercise independent me failure paths with the MLP and a different plan set."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]


def check(work, config, mlp, other, inputs):
    def scenario(name, ranks, *, mixed=False, interrupt=False):
        output = work / (name + ".bin")
        output.write_bytes(b"previous result")
        with ExitStack() as stack:
            procs = {}
            logs = {}
            for n in ranks:
                plan = (other if mixed and n == 1 else mlp) / f"P{n}.mplan"
                cmd = [ROOT / "src/me", plan, "--config", config, "--timeout", "4"]
                if n < 3:
                    cmd.extend(["--inputs", inputs / f"P{n}"])
                if n == 2:
                    cmd.extend(["--output", output])
                # A stopped worker simulates losing a peer during session setup.
                if interrupt and n == 1:
                    cmd.extend(["--timeout", "20"])
                log = work / f"{name}-P{n}.log"
                logs[n] = log
                procs[n] = subprocess.Popen(cmd, stderr=stack.enter_context(log.open("wb")),
                                            stdout=subprocess.DEVNULL)
                stack.callback(procs[n].wait)
                stack.callback(procs[n].kill)
            if interrupt:
                # Signal only the worker belonging to this test's supervisor.
                proc = procs[1]
                children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children")
                deadline = time.monotonic() + 4
                while not children.read_text().split():
                    if time.monotonic() >= deadline:
                        raise RuntimeError("worker never started")
                    time.sleep(.005)
                os.kill(int(children.read_text().split()[0]), signal.SIGKILL)
            assert all(p.wait(timeout=7) != 0 for p in procs.values())
            assert output.read_bytes() == b"previous result"
            print(name, {n: log.read_text().strip().splitlines()[-1] for n, log in logs.items()})
    scenario("missing", [3, 2])
    scenario("mixed", [3, 2, 1], mixed=True)
    scenario("interrupted", [3, 2, 1], interrupt=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "mlp", "other", "inputs"):
        parser.add_argument("--" + name, type=Path, required=True)
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder), **vars(parser.parse_args()))
