# comfyui-rocm-robust-autotune

A ComfyUI custom node with no nodes. It patches TorchInductor at startup to fix two problems
that make `torch.compile` max-autotune slow or wrong on AMD ROCm under Windows.

## 1. Broken kernel timing on ROCm Windows

On Windows, `hipEventElapsedTime` does not give usable per-kernel times. It returns
negative values or ~0.3 µs for real kernels
([pytorch/pytorch#193658](https://github.com/pytorch/pytorch/issues/193658),
[ROCm/TheRock#9383](https://github.com/ROCm/TheRock/issues/9383)).
Inductor takes the minimum over event pairs, so one bad pair picks the autotune winner.
This makes max-autotune and coordinate descent choose slower kernels.

Example, still reproducible on torch 2.16.0a0+rocm10.3.0a20261201:
- RX 9070 XT: stock Inductor measured a ~102 µs kernel as 0.36 µs.
- RX 9060 XT: event pairs reported negative times, down to −10.8 µs.

`robust_benchmarker.py` registers a replacement benchmarker for `cuda`/`hip`.
- It times spans of k and 2k back-to-back calls behind a `torch.cuda._sleep` blocker and uses `(S(2k) − S(k)) / k`, which cancels launch gaps and start-timestamp offsets.
- The blocker length is calibrated once per device, about 5 ms.

It is enabled only on Windows with a ROCm build of PyTorch.

## 2. coordinate descent rerun after every restart (all platforms)

This applies with `TORCHINDUCTOR_FX_GRAPH_CACHE=1` and
`TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=1`. A kernel loaded from the FX graph cache
loses `found_by_coordesc` and misses its `.best_config`, so coordinate descent runs again on
every restart. `coordesc_cache_fix.py` restores both. This is an Inductor bug, not a ROCm one,
so this part is active on every platform.

Measured on an RX 9070 XT after a process restart with a warm cache (max-autotune-no-cudagraphs):

| | coordesc benchmarks | time |
|---|---|---|
| fix off | 12 | 3.14 s |
| fix on | 0 | 1.20 s |

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```
cd ComfyUI/custom_nodes
git clone https://github.com/qweqweewqe7-create/comfyui-rocm-robust-autotune
```

The startup log shows:

```
[rocm-robust-autotune] Inductor GPU benchmarker replaced (calibrated k/2k-call spans behind a blocker)
[rocm-robust-autotune] FXGraphCache coordesc cache-hit patch installed (Config.__setstate__ + recheck_autotune_cache)
```

It only matters for workflows that use `torch.compile` with max-autotune or coordinate descent.
No PyTorch or Triton files are modified, and existing Inductor caches can stay.

## Switches

| Environment variable | Effect |
|---|---|
| `COMFY_ROBUST_AUTOTUNE=0` | keep the stock benchmarker |
| `COMFY_COORDESC_CACHE_FIX=0` | turn off the coordesc cache fix |

Any failure during install is logged as a warning and never blocks ComfyUI startup.

Tested on Windows 11 with an RX 9070 XT and an RX 9060 XT (gfx1201/gfx1200),
torch 2.16.0a0 + ROCm 10.3 nightly.

---

## 한국어 요약

ComfyUI 시작 시 TorchInductor를 패치하는 노드입니다(노드 없음).

1. ROCm Windows에서 GPU 이벤트 타이밍이 음수나 0.3 µs로 잘못 나와 max-autotune이 느린 커널을 고르는 문제를 고칩니다.
2. FX 그래프 캐시를 쓸 때 재시작할 때마다 coordinate descent를 다시 돌리는 Inductor 버그를 고칩니다(모든 플랫폼).

`ComfyUI/custom_nodes`에 넣고 재시작하면 됩니다. 끄려면 위 표의 환경 변수를 `0`으로 설정하세요.

## License

MIT
