#!/usr/bin/env python3
"""Generate public party endpoints and the peer signal placements on this host."""
import argparse
import csv
import ctypes
import json
import hashlib
import os
from pathlib import Path
import subprocess


def topology(indices):
    rows = list(csv.reader(subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"
    ], text=True).splitlines(), skipinitialspace=True))
    devices = {int(i): (uuid, bus) for i, uuid, bus in rows}
    toolkit = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    library = toolkit / "lib64/libcudart.so.12"
    lib = ctypes.CDLL(str(library) if library.exists() else "libcudart.so.12")
    ordinals = []
    uuids = []
    for index in indices:
        uuid, bus = devices[index]
        ordinal = ctypes.c_int()
        if lib.cudaDeviceGetByPCIBusId(ctypes.byref(ordinal), bus[-12:].encode()):
            raise RuntimeError(f"cannot resolve {uuid} on the configuration host")
        ordinals.append(ordinal.value)
        uuids.append(uuid)
    mapped = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        native = []
        for src, dst in ((a, b), (b, a)):
            flag = ctypes.c_int()
            # cudaDevP2PAttrNativeAtomicSupported == 3.
            if lib.cudaDeviceGetP2PAttribute(ctypes.byref(flag), 3, ordinals[src], ordinals[dst]):
                raise RuntimeError("cannot query peer atomics")
            native.append(flag.value)
        if not all(native):
            mapped.append(f"P{a+1}-P{b+1}")
    return uuids, mapped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", nargs=3, type=int, default=[0, 1, 2])
    p.add_argument("--docker", action="store_true")
    p.add_argument("--port", type=int, default=29430)
    p.add_argument("--directory", type=Path, required=True)
    args = p.parse_args()
    if len(set(args.gpus)) != 3:
        p.error("select three distinct GPU indices")
    uuids, mapped = topology(args.gpus)
    dest = args.directory.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    lines, services = [], {}
    edges = ("P1-P2", "P1-P3", "P2-P3")
    for rank, gpu in enumerate(uuids, 1):
        name = f"P{rank}"
        host = name.lower() if args.docker else "127.0.0.1"
        lines.extend([f"[{name}]", f'host = "{host}"', f"port = {args.port+rank-1}", f'gpu = "{gpu}"', ""])
        if args.docker:
            party = dest / name
            party.mkdir(exist_ok=True)
            mounts = [f"{party}/plan:/plan:ro", f"{dest}/parties.toml:/etc/parties.toml:ro",
                      f"{party}/jobs:/jobs:ro", f"{party}/results:/results"]
            for sub in ("plan", "jobs", "results"):
                (party / sub).mkdir(exist_ok=True)
            if rank != 3:
                (party / "inputs").mkdir(exist_ok=True)
                mounts.append(f"{party}/inputs:/private:ro")
            for edge in edges:
                if name in edge.split("-"):
                    mounts.append(f"ipc-{edge}:/ipc/{edge}")
            services[host] = dict(image="gpu-mpc-me:local", command=["sleep", "infinity"],
                working_dir="/opt/gpu-mpc/src", volumes=mounts, cap_drop=["ALL"],
                security_opt=["no-new-privileges:true"], ulimits={"memlock": {"soft": -1, "hard": -1}},
                deploy={"resources": {"reservations": {"devices": [
                    {"driver": "nvidia", "device_ids": uuids, "capabilities": ["gpu"]}]}}})
    lines.append("[mapped_signals]")
    for edge in mapped:
        path = "/ipc/" + edge if args.docker else str(Path("/dev/shm") / f"gpu-mpc-{os.getuid()}-{hashlib.sha256(os.fsencode(dest)).hexdigest()[:16]}-{edge}")
        if not args.docker:
            Path(path).mkdir(mode=0o700, exist_ok=True)
        lines.append(f'{edge} = {json.dumps(path)}')
    if args.docker:
        lines.extend(["", "[ipc_sockets]", *(f'{edge} = "/ipc/{edge}"' for edge in edges)])
        config = dict(services=services, networks={"default": {"internal": True}},
                      volumes={f"ipc-{edge}": {"driver": "local", "driver_opts": {
                          "type": "tmpfs", "device": "tmpfs", "o": "mode=0700"}} for edge in edges})
        (dest / "compose.json").write_text(json.dumps(config, indent=2) + "\n")
    (dest / "parties.toml").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
