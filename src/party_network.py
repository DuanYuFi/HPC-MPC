"""Single-host TCP rendezvous for three independent CUDA processes."""
import csv
import json
import os
import re
import secrets
import socket
import struct
import subprocess
import time
import tomllib
from pathlib import Path
from uuid import UUID


def configuration(path):
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    parties = [cfg[f"P{i}"] for i in (1, 2, 3)]
    for p in parties:
        if not p["gpu"].startswith("GPU-") or "GPU-" + str(UUID(p["gpu"][4:])) != p["gpu"]:
            raise ValueError("expected a full physical GPU UUID")
        if not p["host"] or not 0 < p["port"] < 65536:
            raise ValueError("invalid party endpoint")
    if len({p["gpu"] for p in parties}) != 3 or len({(p["host"], p["port"]) for p in parties}) != 3:
        raise ValueError("party GPUs and listening endpoints must be distinct")
    return parties, cfg.get("mapped_signals", {}), cfg.get("ipc_sockets", {})


def v100_link_cutoffs(parties, mapped):
    """Resolve NVLink labels by physical UUID before CUDA_VISIBLE_DEVICES is narrowed."""
    cutoffs = [[0] * 3 for _ in parties]
    try:
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL)
        devices = {uuid: ("GPU" + index, name) for index, uuid, name in
                   csv.reader(inventory.splitlines(), skipinitialspace=True)}
        selected = [devices[p["gpu"]] for p in parties]
        if not all("V100" in name for _, name in selected):
            return cutoffs
        topology = subprocess.check_output(["nvidia-smi", "topo", "-m"],
                                           text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError, KeyError):
        return cutoffs
    # Some driver versions emit terminal underline sequences even through a pipe.
    rows = [line.split() for line in re.sub(r"\x1b\[[0-9;]*m", "", topology).splitlines()]
    header = next((row for row in rows if row and row[0].startswith("GPU")), [])
    links = {row[0]: dict(zip(header, row[1:])) for row in rows if row and row is not header}
    for a in range(3):
        for b in range(a + 1, 3):
            left, right = selected[a][0], selected[b][0]
            label = links.get(left, {}).get(right)
            if (f"P{a+1}-P{b+1}" not in mapped and
                    links.get(right, {}).get(left) == label):
                cutoffs[a][b] = cutoffs[b][a] = {"NV1": 448 * 1024, "NV2": 192 * 1024}.get(label, 0)
    return cutoffs


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("three-party session timed out")
    return seconds


def receive(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("peer disconnected")
        data.extend(chunk)
    return bytes(data)


def exchange(sock, payload):
    message = json.dumps(payload).encode()
    sock.sendall(struct.pack("!I", len(message)) + message)
    size, = struct.unpack("!I", receive(sock, 4))
    if size > 4096:
        raise ValueError("invalid rendezvous message")
    return json.loads(receive(sock, size))


def rendezvous(stack, parties, mapped, ipc, rank, job, deadline):
    sockets, signals = [-1] * 3, [-1] * 3
    handles = [-1] * 3
    local = parties[rank]
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((local["host"], local["port"]))
        listener.listen(2)
        for index in range(2):
            # Connect to smaller ranks first. Incoming connections can arrive in any order.
            if index < rank:
                peer = index
                address = parties[peer]["host"], parties[peer]["port"]
                while True:
                    try:
                        sock = socket.create_connection(address, min(1, remaining(deadline)))
                        break
                    except (ConnectionRefusedError, socket.timeout):
                        time.sleep(min(0.05, remaining(deadline)))
            else:
                listener.settimeout(remaining(deadline))
                sock, _ = listener.accept()
                peer = None
            stack.enter_context(sock)
            sock.settimeout(remaining(deadline))
            nonce = secrets.token_hex(16)
            hello = exchange(sock, dict(job=job, rank=rank, gpu=local["gpu"], nonce=nonce))
            other = hello["rank"]
            if type(other) is not int or other not in range(3) or (
                    other != peer if peer is not None else other <= rank):
                raise ValueError("unexpected peer rank")
            peer_ips = {addr[4][0] for addr in socket.getaddrinfo(
                parties[other]["host"], parties[other]["port"], socket.AF_INET, socket.SOCK_STREAM)}
            if sock.getpeername()[0] not in peer_ips:
                raise ValueError("unexpected peer network address")
            if sockets[other] != -1 or hello["job"] != job or hello["gpu"] != parties[other]["gpu"]:
                raise ValueError("peer configuration, plan set or batch count mismatch")
            key = f"P{min(rank, other)+1}-P{max(rank, other)+1}"
            remote_nonce = hello["nonce"]
            if len(remote_nonce) != 32 or any(c not in "0123456789abcdef" for c in remote_nonce):
                raise ValueError("invalid peer nonce")
            if key in ipc:
                name = "ipc-" + (nonce if rank < other else remote_nonce)
                path = Path(ipc[key]) / name
                if rank < other:
                    with socket.socket(socket.AF_UNIX) as endpoint:
                        endpoint.bind(str(path))
                        stack.callback(path.unlink, missing_ok=True)
                        endpoint.listen(1)
                        endpoint.settimeout(remaining(deadline))
                        sock.sendall(b"F")
                        channel, _ = endpoint.accept()
                        path.unlink()
                else:
                    if receive(sock, 1) != b"F":
                        raise ValueError("missing CUDA descriptor endpoint")
                    channel = socket.socket(socket.AF_UNIX)
                    try:
                        channel.connect(str(path))
                    except OSError:
                        channel.close()
                        raise
                stack.enter_context(channel)
                handles[other] = channel.fileno()
            if key in mapped:
                name = "gpu-mpc-" + (nonce if rank < other else remote_nonce)
                path = Path(mapped[key]) / name
                if rank < other:
                    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
                    stack.callback(path.unlink, missing_ok=True)
                    stack.callback(os.close, fd)
                    sock.sendall(b"S")
                    if receive(sock, 1) != b"A":
                        raise ValueError("signal mapping failed")
                    path.unlink()
                else:
                    if receive(sock, 1) != b"S":
                        raise ValueError("missing signal mapping")
                    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
                    stack.callback(os.close, fd)
                    sock.sendall(b"A")
                signals[other] = fd
            sock.setblocking(True)
            sockets[other] = sock
    return sockets, signals, handles
