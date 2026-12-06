"""Replace TorchInductor's GPU benchmarker on ROCm Windows and fix coordesc FXGraphCache misses.

1. hipEventElapsedTime on Windows returns negative / ~0.3 us values (pytorch/pytorch#193658,
   ROCm/TheRock#9383), so max-autotune and coordinate descent can pick much slower kernels.
   See robust_benchmarker.py. Set COMFY_ROBUST_AUTOTUNE=0 to disable.
2. Bundled StaticAutotuners in FXGraphCache drop ``found_by_coordesc`` on unpickle and miss
   ``.best_config`` in ``recheck_autotune_cache`` when narrowed to 1 config.
   See coordesc_cache_fix.py. Set COMFY_COORDESC_CACHE_FIX=0 to disable.
"""

import logging
import os

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

if os.environ.get("COMFY_ROBUST_AUTOTUNE", "1") != "0":
    try:
        import torch

        if os.name == "nt" and getattr(torch.version, "hip", None):
            from . import robust_benchmarker

            robust_benchmarker.install()
            logging.info(
                "[rocm-robust-autotune] Inductor GPU benchmarker replaced "
                "(calibrated k/2k-call spans behind a blocker)"
            )
    except Exception as e:  # never block ComfyUI startup
        logging.warning(f"[rocm-robust-autotune] not installed: {e}")

if os.environ.get("COMFY_COORDESC_CACHE_FIX", "1") != "0":
    try:
        from . import coordesc_cache_fix

        coordesc_cache_fix.install()
        logging.info(
            "[rocm-robust-autotune] FXGraphCache coordesc cache-hit patch installed "
            "(Config.__setstate__ + recheck_autotune_cache)"
        )
    except Exception as e:  # never block ComfyUI startup
        logging.warning(f"[rocm-robust-autotune] coordesc cache fix not installed: {e}")
