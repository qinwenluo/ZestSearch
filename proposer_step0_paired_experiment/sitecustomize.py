"""Install the trainer override lazily, without importing torch at startup.

Ray assigns ``CUDA_VISIBLE_DEVICES`` after its Python worker process starts.
Importing AGS/torch directly from sitecustomize would initialize CUDA too early
and can make several FSDP ranks select the same physical GPU. This hook waits
until TaskRunner naturally imports ``trainer.ago_ray_trainer`` and patches only
after that module has finished loading.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys


TARGET_MODULE = "trainer.ago_ray_trainer"


def _install_after_trainer_import() -> None:
    try:
        from proposer_step0_paired_experiment.step0_runner import install_patch

        install_patch()
    except BaseException as exc:
        print(
            f"[proposer-step0-paired] REQUIRED deferred Ray patch failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise


class _PatchAfterLoad(importlib.abc.Loader):
    def __init__(self, delegate):
        self.delegate = delegate

    def create_module(self, spec):
        creator = getattr(self.delegate, "create_module", None)
        return creator(spec) if creator is not None else None

    def exec_module(self, module):
        self.delegate.exec_module(module)
        _install_after_trainer_import()


class _TrainerPatchFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET_MODULE:
            return None

        # One-shot delegation avoids recursively resolving this same module.
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot locate required module {fullname}")
        spec.loader = _PatchAfterLoad(spec.loader)
        return spec


if os.environ.get("STEP0_RAY_PATCH_EXPECTED") == "1":
    if TARGET_MODULE in sys.modules:
        _install_after_trainer_import()
    else:
        sys.meta_path.insert(0, _TrainerPatchFinder())
