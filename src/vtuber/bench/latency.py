"""Wall-clock latency measurement, and the optimisations that matter at this size.

The headline finding of this project, and the thing a FLOP budget alone will
lie to you about: a 9.7 GFLOP keyframe takes ~16 ms on an RTX 3080, where its
compute cost should be ~0.3 ms. The model is small enough that it is entirely
**launch bound** -- a hundred-odd tiny kernels, each a few microseconds of work
behind a few microseconds of dispatch overhead.

So the lever is not fewer FLOPs, it is fewer dispatches:

  * `channels_last` lets cuDNN pick NHWC kernels, which also fuse better;
  * **CUDA graph capture** replays the entire tick as one submission, removing
    per-kernel launch cost almost entirely;
  * `torch.compile` fuses the elementwise chains (silu/norm/add) that make up
    most of the kernel *count* while being nearly free in FLOPs.

The same reasoning transfers to the WebGPU target, where per-dispatch overhead
is worse than CUDA's, which is why the export path bundles ops aggressively.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

import torch


@dataclass
class LatencyResult:
    name: str
    p50_ms: float
    p99_ms: float
    mean_ms: float
    min_ms: float
    n: int

    def __str__(self) -> str:
        return (f"{self.name:34s} p50 {self.p50_ms:7.3f}  p99 {self.p99_ms:7.3f}  "
                f"min {self.min_ms:7.3f} ms")


def time_callable(fn, *, warmup: int = 30, iters: int = 100,
                  name: str = "fn", cuda: bool = True) -> LatencyResult:
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return LatencyResult(
        name=name,
        p50_ms=statistics.median(samples),
        p99_ms=samples[min(len(samples) - 1, int(0.99 * len(samples)))],
        mean_ms=statistics.fmean(samples),
        min_ms=samples[0],
        n=iters,
    )


class CudaGraphRunner:
    """Captures a module's forward into a CUDA graph and replays it.

    Inputs become static buffers: `run(*new_inputs)` copies into them and
    replays, so the call signature stays the same while the dispatch cost
    collapses to a single graph launch. Shapes are frozen at capture time,
    which is fine here -- the runtime only ever uses batch 1 at one resolution.
    """

    def __init__(self, module: torch.nn.Module, inputs: tuple, warmup: int = 5):
        self.module = module.eval()
        self.static_inputs = tuple(
            i.clone() if torch.is_tensor(i) else i for i in inputs
        )
        # Warm up on a side stream before capture, per CUDA graph requirements.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(warmup):
                self.module(*self.static_inputs)
        torch.cuda.current_stream().wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode():
            with torch.cuda.graph(self.graph):
                self.static_output = self.module(*self.static_inputs)

    def run(self, *inputs) -> torch.Tensor:
        for dst, src in zip(self.static_inputs, inputs):
            if torch.is_tensor(dst):
                dst.copy_(src)
        self.graph.replay()
        return self.static_output

    def __call__(self, *inputs):
        return self.run(*inputs)


def benchmark_component(module: torch.nn.Module, inputs: tuple, name: str,
                        *, device="cuda", dtype=torch.float16,
                        try_graph: bool = True,
                        try_compile: bool = False) -> list[LatencyResult]:
    """Measure one component eager / channels_last / graphed / compiled."""
    results: list[LatencyResult] = []
    module = module.to(device, dtype).eval()
    inputs = tuple(
        i.to(device, dtype) if torch.is_tensor(i) and i.is_floating_point()
        else (i.to(device) if torch.is_tensor(i) else i)
        for i in inputs
    )

    with torch.inference_mode():
        results.append(time_callable(lambda: module(*inputs),
                                     name=f"{name} eager"))

        cl_mod = module.to(memory_format=torch.channels_last)
        cl_in = tuple(
            i.to(memory_format=torch.channels_last) if torch.is_tensor(i) and i.dim() == 4 else i
            for i in inputs
        )
        results.append(time_callable(lambda: cl_mod(*cl_in),
                                     name=f"{name} channels_last"))

    if try_graph and torch.cuda.is_available():
        try:
            runner = CudaGraphRunner(module, inputs)
            results.append(time_callable(lambda: runner.run(*inputs),
                                         name=f"{name} cudagraph"))
        except Exception as exc:  # capture is fussy; report instead of dying
            print(f"    [cudagraph unavailable for {name}: {type(exc).__name__}: {exc}]")

    if try_compile:
        try:
            compiled = torch.compile(module, mode="max-autotune-no-cudagraphs")
            with torch.inference_mode():
                results.append(time_callable(lambda: compiled(*inputs),
                                             warmup=12, iters=60,
                                             name=f"{name} compiled"))
        except Exception as exc:
            print(f"    [compile failed for {name}: {type(exc).__name__}]")

    return results
