"""Fix FXGraphCache + TritonBundler + coordinate_descent_tuning cache misses.

Two bugs combine to make TorchInductor re-run coordinate_descent_tuning from scratch on
every process restart / shape switch when TORCHINDUCTOR_FX_GRAPH_CACHE=1 and
TORCHINDUCTOR_BUNDLE_TRITON_INTO_FX_GRAPH_CACHE=1 are used with max-autotune:

1. ``triton.runtime.autotuner.Config.__setstate__`` restores only Triton's 7 built-in
   fields and silently drops Inductor's dynamic attributes (``found_by_coordesc``,
   ``found_by_combo_autotune``, ``extra_options``) when unpickling a bundled
   ``StaticAutotuner`` from FXGraphCache.
2. ``CachingAutotuner.recheck_autotune_cache`` hashes ``[r.config for r in self.compile_results]``
   to query ``.best_config``. When the graph was originally saved after an autotune cache hit,
   ``self.compile_results`` only contains the single winning config (len == 1), so its hash
   never matches the ``.best_config`` file's ``configs_hash`` (computed over the original 5-6
   heuristic configs). ``recheck_autotune_cache`` therefore always misses, leaves
   ``found_by_coordesc`` unset/False, and runtime triggers full coordinate descent again.

This module monkeypatches both in-process so PyTorch/Triton site-packages remain unmodified
(preserving ``torch_key()`` and existing caches, and surviving ROCm/PyTorch upgrades).
"""

from __future__ import annotations

import os

_installed = False

_PRESERVED_CONFIG_ATTRS = (
    "found_by_coordesc",
    "found_by_combo_autotune",
    "extra_options",
)


def install() -> bool:
    """Install the Triton Config unpickle + Inductor recheck_autotune_cache fixes."""
    global _installed
    if _installed:
        return True

    import triton
    from torch._dynamo.utils import dynamo_timed
    from torch._inductor.runtime import triton_heuristics as th
    from torch._inductor.runtime.autotune_cache import AutotuneCache
    from torch._inductor.runtime.runtime_utils import triton_config_to_hashable

    # 1) Preserve Inductor's dynamic Config attributes across pickle roundtrips.
    cfg_cls = triton.Config
    if not getattr(cfg_cls.__setstate__, "_comfy_coordesc_patched", False):
        orig_setstate = cfg_cls.__setstate__

        def _preserving_setstate(self, state):
            orig_setstate(self, state)
            if isinstance(state, dict):
                for attr in _PRESERVED_CONFIG_ATTRS:
                    if attr in state:
                        setattr(self, attr, state[attr])

        _preserving_setstate._comfy_coordesc_patched = True  # type: ignore[attr-defined]
        cfg_cls.__setstate__ = _preserving_setstate  # type: ignore[method-assign]

    # 2) Fall back to the original AutotuneCache.configs_hash in recheck_autotune_cache
    #    when a bundled StaticAutotuner only holds the already-narrowed winning config.
    autotuner_cls = th.CachingAutotuner
    if not getattr(autotuner_cls.recheck_autotune_cache, "_comfy_coordesc_patched", False):
        orig_recheck = autotuner_cls.recheck_autotune_cache

        def _fixed_recheck_autotune_cache(self, reload_kernel_from_src):
            orig_recheck(self, reload_kernel_from_src)

            info = getattr(self, "autotune_cache_info", None) or {}
            if info.get("autotune_cache_state") != "miss":
                return
            if (
                self.filename is None
                or self.inductor_meta.get("force_disable_caches", False)
                or os.environ.get("TRITON_INTERPRET", "0") == "1"
            ):
                return

            orig_ac = getattr(self.save_cache_hook, "__self__", None)
            if not isinstance(orig_ac, AutotuneCache) or not orig_ac.configs_hash:
                return

            ac = AutotuneCache.create(
                self.inductor_meta, self.filename, orig_ac.configs_hash
            )
            if ac is None:
                return

            configs = [result.config for result in self.compile_results]
            best_config = ac.read_best(self.inductor_meta, configs)
            if best_config is None:
                return

            self.autotune_cache_info = {
                "best_config": triton_config_to_hashable(best_config),
                "autotune_cache_state": "hit",
            }
            found_by_coordesc = getattr(best_config, "found_by_coordesc", False)
            best_config_hash = triton_config_to_hashable(best_config)

            for compile_result in self.compile_results:
                if triton_config_to_hashable(compile_result.config) == best_config_hash:
                    compile_result.config.found_by_coordesc = found_by_coordesc
                    self.compile_results = [compile_result]
                    return

            with dynamo_timed("CachingAutotuner.slow_precompile_config"):
                if self.fn.fn is None:
                    self.fn = reload_kernel_from_src().fn
                compiled = self._precompile_config(best_config)
                compiled.config.found_by_coordesc = found_by_coordesc
                self.compile_results = [compiled]

        _fixed_recheck_autotune_cache._comfy_coordesc_patched = True  # type: ignore[attr-defined]
        autotuner_cls.recheck_autotune_cache = _fixed_recheck_autotune_cache  # type: ignore[method-assign]

    _installed = True
    return True
