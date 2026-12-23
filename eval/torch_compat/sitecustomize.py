"""Compatibility shim for PyTorch < 2.14 running vLLM 0.35 compilation.

vLLM 0.35 calls `torch.fx.passes.split_module.split_module(..., tuple_return=True)`.
PyTorch added `tuple_return` after 2.11. This startup shim (loaded only when this
directory is on PYTHONPATH) wraps `split_module` so that when `tuple_return=True`:
  1. every single-output FX submodule returns a 1-tuple `(value,)`;
  2. the parent graph unpacks it via `operator.getitem(submod_call, 0)`.
Submodules that already return a tuple are left unchanged. When `tuple_return`
is not requested, the original `split_module` runs untouched.
"""

from __future__ import annotations

import inspect
import operator
import os
import sys

import torch
import torch.fx.passes.split_module as _sm_pkg_attr
from torch.fx.passes import split_module as _split_module_mod


def isolated_cache_root(current_root: str | None) -> str:
    default_root = current_root or os.path.expanduser("~/.cache/vllm")
    if os.path.basename(os.path.normpath(default_root)) == "tuple-return-shim":
        return default_root
    return os.path.join(default_root, "tuple-return-shim")

_orig_split_module = _split_module_mod.split_module
_support_mod = sys.modules.get("torch.fx.passes.split_module")
if _support_mod is not None:
    _orig_split_module_func = getattr(
        _support_mod, "split_module", _orig_split_module
    )
else:
    _orig_split_module_func = _orig_split_module

_supports_tuple_return = (
    "tuple_return" in inspect.signature(_orig_split_module_func).parameters
)


def _split_module_with_tuple_return(*args, **kwargs):
    tuple_return = kwargs.pop("tuple_return", False)
    if _supports_tuple_return:
        kwargs["tuple_return"] = tuple_return
        return _orig_split_module_func(*args, **kwargs)

    sig_params = inspect.signature(_orig_split_module_func).parameters
    filtered = {
        key: value
        for key, value in kwargs.items()
        if key in sig_params
    }
    split_gm = _orig_split_module_func(*args, **filtered)
    if not tuple_return:
        return split_gm

    for node in list(split_gm.graph.nodes):
        if node.op != "call_module":
            continue
        submod = split_gm.get_submodule(node.target)
        if not isinstance(submod, torch.fx.GraphModule):
            continue
        output_nodes = [
            n for n in submod.graph.nodes if n.op == "output"
        ]
        if len(output_nodes) != 1:
            continue
        out_val = output_nodes[0].args[0]
        if isinstance(out_val, (tuple, list)):
            continue
        with submod.graph.inserting_before(output_nodes[0]):
            submod.graph.output((out_val,))
        submod.recompile()

        with split_gm.graph.inserting_after(node):
            getitem = split_gm.graph.call_function(
                operator.getitem, args=(node, 0)
            )
        for user in list(node.users):
            if user is not getitem:
                user.replace_input_with(node, getitem)

    split_gm.recompile()
    return split_gm


if not _supports_tuple_return:
    # Isolate AOT compile caches produced with the tuple_return shim so they
    # never collide with caches built against a different graph convention.
    os.environ["VLLM_CACHE_ROOT"] = isolated_cache_root(
        os.environ.get("VLLM_CACHE_ROOT")
    )
    _split_module_mod.split_module = _split_module_with_tuple_return
    # In PyTorch 2.11 `torch.fx.passes.split_module` package exports the function
    # as its package-level attribute, while the submodule is
    # `torch.fx.passes.split_module.split_module`.
    _sm_pkg_attr.split_module = _split_module_with_tuple_return
    if _support_mod is not None:
        _support_mod.split_module = _split_module_with_tuple_return
