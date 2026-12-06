"""Robust replacement for TorchInductor's CUDA/HIP benchmarker on ROCm Windows.

hipEventElapsedTime on Windows (gfx1200/gfx1201 tested) does not give usable per-kernel times
(pytorch/pytorch#193658, ROCm/TheRock#9383, ROCm/rocm-systems#12925):
  - a start event recorded while the stream is still busy (Inductor's L2-flush buffer.zero_(),
    or any earlier kernel) gets a timestamp around the end of the *next* kernel, so a pair around
    one kernel reads ~0.3-2 us or negative;
  - a start event recorded on an idle stream gets a timestamp from before the host has even
    launched the kernel, so the pair includes tens of us of launch/submission latency.
Inductor takes the minimum over pairs, so one bad pair decides the autotune winner (and can make
coordinate descent divide by zero). Dropping non-positive pairs and taking the median is not
enough: for kernels under ~10 us most pairs are wrong.

This replacement times spans instead of single calls:
  flush L2, sync, queue a torch.cuda._sleep blocker, start, fn x k, stop
The blocker keeps the GPU busy until all k launches are queued, so the span has no host launch
gaps. Because the start timestamp may still land after the first call, it measures spans of k
and 2k calls and uses (S(2k) - S(k)) / k, which cancels that and any other fixed offset.
The result is a warm-L2 per-call time (only the first call of a span follows the flush).

Install it with `import robust_benchmarker; robust_benchmarker.install()` before torch.compile runs.
It goes through torch._inductor.runtime.benchmarking.register_benchmarker, so PyTorch files are
not modified.
"""

import statistics
import time

import torch

_installed = False

_SPAN_MS = 0.5  # target GPU time of the shorter (k-call) span
# Caps the launches per span: the blocker has to outlast the host enqueuing 2k calls (Triton
# launches cost ~10-20 us each), and k = 64 already puts span jitter far below 0.1 us per call.
_MAX_K = 64
_REPS = 5
# On ROCm (e.g. RDNA4 gfx1200/gfx1201), torch.cuda._sleep counts 100 MHz wall_clock64 ticks,
# NOT 3.5 GHz shader-clock cycles. Calibrate once per device so the blocker is neither short
# nor 35x longer than intended.
_SLEEP_CYCLES_PER_US_CACHE: dict[int, float] = {}
_MAX_BLOCK_US = 10_000.0  # cap blocker at 10 ms to guard against one-off WDDM/GC enqueue spikes


def _get_sleep_cycles_per_us() -> float:
    dev = torch.cuda.current_device()
    cached = _SLEEP_CYCLES_PER_US_CACHE.get(dev)
    if cached is not None:
        return cached

    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    cycles = 500_000
    dt_us = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        torch.cuda._sleep(cycles)
        torch.cuda.synchronize()
        dt_us = (time.perf_counter() - t0) * 1e6
        if dt_us >= 2000.0:
            break
        cycles *= 10
    # 15% safety margin so the blocker never finishes before host enqueue completes.
    rate = max(10.0, min(5000.0, (cycles / max(dt_us, 1.0)) * 1.15))
    _SLEEP_CYCLES_PER_US_CACHE[dev] = rate
    return rate


def _robust_cuda_bench(self, fn, *, warmup=None, rep=None, **kwargs):
    from torch._inductor.runtime import benchmarking as bm

    return_mode = kwargs.get("return_mode", "min")
    grad_to_none = kwargs.get("grad_to_none")

    if not kwargs.get("is_vetted_benchmarking", False):
        bm.may_ban_benchmarking()

    sleep_cycles_per_us = _get_sleep_cycles_per_us()

    torch.cuda.synchronize()
    fn()  # warmup; also surfaces invalid-config errors like the stock path
    torch.cuda.synchronize()

    buffer = torch.empty(self.get_device_cache_size("cuda") // 4, dtype=torch.int, device="cuda")

    def span(k, block_us):
        """GPU time of k back-to-back calls (ms, may be off by about one call) and host enqueue time (us)."""
        buffer.zero_()
        torch.cuda.synchronize()
        if block_us > 0:
            torch.cuda._sleep(int(block_us * sleep_cycles_per_us))
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        t = time.perf_counter()
        for _ in range(k):
            if grad_to_none is not None:
                for x in grad_to_none:
                    x.grad = None
            fn()
        enqueue_us = (time.perf_counter() - t) * 1e6
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e), enqueue_us

    # host enqueue cost per call (sizes the blocker), then a rough per-call GPU time to pick k;
    # the blocked 16-call span may miss about one call, hence / 15
    _, enqueue_us = span(16, 0)
    per_call_enqueue_us = enqueue_us / 16

    def block_for(n):
        return min(_MAX_BLOCK_US, 2 * n * per_call_enqueue_us + 50)

    est_ms = max(span(16, block_for(16))[0] / 15, 1e-3)
    k = max(2, min(_MAX_K, int(_SPAN_MS / est_ms)))

    samples = []
    for _ in range(_REPS):
        short, _ = span(k, block_for(k))
        long, _ = span(2 * k, block_for(2 * k))
        per_call = (long - short) / k
        if per_call > 0:
            samples.append(per_call)
    del buffer

    if return_mode == "all":
        return samples
    if not samples:
        return float("inf")
    return statistics.median(samples)


def install():
    global _installed
    if _installed:
        return
    from torch._inductor.runtime.benchmarking import register_benchmarker

    register_benchmarker("cuda", _robust_cuda_bench, override=True)
    # ROCm DeviceProperties dispatches Triton benchmarks through "hip".
    register_benchmarker("hip", _robust_cuda_bench, override=True)
    _installed = True
