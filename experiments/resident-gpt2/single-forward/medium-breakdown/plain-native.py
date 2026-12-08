"""Profile native-gather ATen dispatch intervals or Kineto CUDA activities on one V100."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from runpy import run_path
import sys
import time

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("single_forward", type=Path, help="single-forward benchmark source directory")
cli.add_argument("data", type=Path)
cli.add_argument("output", type=Path)
cli.add_argument("--events", action="store_true", help="time native dispatch intervals on the CUDA stream")
args = cli.parse_args()
sys.path.insert(0, str(args.single_forward))
profile = run_path(str(args.single_forward / "profile-plain.py"))
from run import ROOT, compare, fixture_id, load_refs, save

model = run_path(str(ROOT / "src/gpt2-medium.py"))["model_factory"]().eval()
refs = load_refs(args.data)
for name, tensor in model.state_dict().items():
    data = np.fromfile(args.data / "weights" / (name + ".bin"), np.float32).reshape(tensor.shape)
    tensor.copy_(torch.from_numpy(data))
torch.backends.cuda.matmul.allow_tf32 = False
model.cuda()
ids = [torch.from_numpy(np.fromfile(args.data / f"tokens{i}/input0.bin", np.int32)).reshape(2, 8).cuda()
       for i in (0, 1)]
class DispatchEvents(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.events = []
        self.names = []

    def record(self):
        position = len(self.names)
        if position == len(self.events):
            self.events.append(torch.cuda.Event(enable_timing=True))
        self.events[position].record()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self.names.append(func._schema.name)
        self.record()
        return result

    def begin(self):
        self.names.clear()
        self.record()

    def durations(self):
        torch.cuda.synchronize()
        sums = defaultdict(float)
        for i, name in enumerate(self.names):
            sums[name] += self.events[i].elapsed_time(self.events[i + 1])
        return dict(sums)


dispatch = DispatchEvents()
rows = []
with torch.inference_mode():
    for i in range(22):
        active = i >= 2
        if active and not args.events:
            kineto = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA])
            kineto.__enter__()
        start = time.monotonic_ns()
        if args.events:
            dispatch.begin()
        with dispatch if args.events else nullcontext():
            logits = profile["forward"](model, ids[i % 2]).cpu().numpy()
        if args.events:
            torch.cuda.synchronize()
        wall = (time.monotonic_ns() - start) / 1e6
        activities = defaultdict(float)
        if args.events:
            activities = dispatch.durations()
        elif active:
            kineto.__exit__(None, None, None)
            events = kineto.events()
            for event in events:
                if not event.kernels:
                    continue
                parent = event
                while parent and not parent.name.startswith("aten::"):
                    parent = parent.cpu_parent
                label = parent.name if parent else "unattributed"
                activities[label] += sum(k.duration for k in event.kernels) / 1000
            # Each kernel or memcpy must be counted exactly once.
            device_us = sum(e.time_range.elapsed_us() for e in events
                            if e.device_type == torch.autograd.DeviceType.CUDA)
            attributed_us = sum(activities.values()) * 1000
            if not np.isclose(attributed_us, device_us, atol=0.5, rtol=1e-4):
                raise ValueError(f"activity coverage: {attributed_us} vs {device_us} us")
        checks = compare(logits, refs[i % 2])
        if checks["max_abs"] > 0.0002:
            raise ValueError(checks)
        rows.append(dict(request=i, warmup=not active, token_set=i % 2, wall_ms=wall,
                         **{("event_ms" if args.events else "activity_ms"): dict(activities)}, **checks))
save(args.output, dict(fixture_sha256=fixture_id(args.data), gpu=torch.cuda.get_device_name(),
                       torch=str(torch.__version__), batches=rows))
