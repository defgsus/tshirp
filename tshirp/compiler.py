import hashlib
import itertools
import sys
import textwrap
import importlib.util
from pathlib import Path
from typing import Any

from .nodes import AudioNode, VariableType


def compile_code_to_module(
        src: str,
        path: str|Path = Path(__file__).parent / ".cache",
):
    h = hashlib.sha1(src.encode()).hexdigest()[:16]
    module_name = f"source_{h}"
    filename = Path(path) / f"{module_name}.py"
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(src)

    spec = importlib.util.spec_from_file_location(module_name, filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
        return mod
    except:
        sys.modules.pop(module_name, None)
        raise


def get_all_nodes(node: AudioNode) -> list[AudioNode]:
    def _get_all_nodes(node: AudioNode, nodes: set[AudioNode]):
        nodes.add(node)
        for p in node.parents():
            if p not in nodes:
                _get_all_nodes(p, nodes)
    nodes = set()
    _get_all_nodes(node, nodes)
    return list(nodes)


def get_node_code(output_node: AudioNode) -> tuple[str, dict[str, float], dict[str, int], dict[str, Any]]:
    nodes = get_all_nodes(output_node)
    state_vars: dict[str, VariableType] = {}
    const_vars: dict[str, Any] = {}
    for node in nodes:
        for name, value in node.state_vars().items():
            if name in state_vars:
                raise ValueError(f"Duplicate state variable '{name}' from node {node}")
            state_vars[name] = value
        for name, value in node.constant_vars().items():
            if name in const_vars:
                raise ValueError(f"Duplicate constant variable '{name}' from node {node}")
            const_vars[name] = value

    state_vars_f32: dict[str, float] = {
        name: state_vars[name]
        for name in sorted(state_vars)
        if isinstance(state_vars[name], float)
    }
    state_vars_i64: dict[str, int] = {
        name: state_vars[name]
        for name in sorted(state_vars)
        if isinstance(state_vars[name], int)
    }

    state_in_code = "\n".join(itertools.chain(
        (
            f"{v} = state_f32[channel, {i}]"
            for i, v in enumerate(state_vars_f32)
        ),
        (
            f"{v} = state_i64[channel, {i}]"
            for i, v in enumerate(state_vars_i64)
        )
    ))
    state_out_code = "\n".join(itertools.chain(
        (
            f"state_f32[channel, {i}] = {v}"
            for i, v in enumerate(state_vars_f32)
        ),
        (
            f"state_i64[channel, {i}] = {v}"
            for i, v in enumerate(state_vars_i64)
        )
    ))
    proc_code = output_node.gen_code(set())
    proc_code = textwrap.dedent(f"""
num_channels, num_frames = output.shape
for channel in range(num_channels):
{textwrap.indent(state_in_code, "    ")}
    for frame in range(num_frames):
{textwrap.indent(proc_code, "        ")}
        output[channel, frame] = {output_node.output_name}
{textwrap.indent(state_out_code, "    ")}
""")

    constants = ""
    if const_vars:
        constants = ", " + ", ".join(sorted(const_vars.keys()))

    code = f"""
import numpy as np
import numpy.typing as npt
from numba import njit

AudioArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]

@njit(cache=True, fastmath=True)
def kernel(output: AudioArray, state_f32: AudioArray, state_i64: IntArray, notes: AudioArray, sample_rate: int{constants}):
{textwrap.indent(proc_code, "    ")}
    """
    return code, state_vars_f32, state_vars_i64, const_vars


def compile_node(node: AudioNode):
    code, state_vars_f32, state_vars_i64, const_vars = get_node_code(node)
    return compile_code_to_module(code).kernel, state_vars_f32, state_vars_i64, const_vars

