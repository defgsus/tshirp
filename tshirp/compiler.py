import dataclasses
import hashlib
import itertools
import sys
import textwrap
import importlib.util
from multiprocessing.managers import Value
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sympy.liealgebras.type_e import TypeE

from .nodes import AudioNode, VariableType, AudioArray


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


@dataclasses.dataclass
class NodeCode:
    code: str
    state_vars_f32: dict[str, float]
    state_vars_i64: dict[str, int]
    state_vars_buffer: dict[str, int]
    const_vars: dict[str, Any]


def get_node_code(output_node: AudioNode) -> NodeCode:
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

    state_vars_f32: dict[str, float] = {}
    state_vars_i64: dict[str, int] = {}
    state_vars_buffer: dict[str, int] = {}
    for name in sorted(state_vars):
        value = state_vars[name]
        if isinstance(value, float):
            state_vars_f32[name] = value
        elif isinstance(value, int):
            state_vars_i64[name] = value
        elif isinstance(state_vars[name], (tuple, list)) and state_vars[name] and isinstance(state_vars[name][0], int):
            if name in const_vars:
                raise ValueError(f"state_vars '{name}' duplicates name in const_vars")
            state_vars_buffer[name] = value[0]
        else:
            raise TypeError(f"Invalid type in state_vars['{name}']: {type(value).__name__}")

    state_in_code = "\n".join(itertools.chain(
        (
            f"{v} = state_f32[channel, {i}]"
            for i, v in enumerate(state_vars_f32)
        ),
        (
            f"{v} = state_i64[channel, {i}]"
            for i, v in enumerate(state_vars_i64)
        ),
        (
            f"{n} = {n}_ch[channel]"
            for n in state_vars_buffer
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

    extra_output_state_code = []
    extra_output_names = set()
    for node in nodes:
        if node._extra_output_state_vars:
            for n in sorted(node._extra_output_state_vars):
                if n in extra_output_names:
                    raise ValueError(f"Duplicate extra output variable '{n}' for node {node}")
                extra_output_state_code.append(f"{n} = {node.output_name}")
    extra_output_state_code = "\n".join(extra_output_state_code)

    proc_code = output_node.gen_code(set())
    if extra_output_state_code:
        proc_code = f"{proc_code}\n{extra_output_state_code}"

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
    buffers = ""
    if const_vars:
        constants = ",\n" + textwrap.indent("\n".join(f"{v}," for v in sorted(const_vars.keys())), "    ")
    if state_vars_buffer:
        buffers = ",\n" + textwrap.indent("\n".join(f"{v}_ch," for v in sorted(state_vars_buffer.keys())), "    ")

    code = f"""
import numpy as np
import numpy.typing as npt
from numba import njit

AudioArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]

@njit(cache=True, fastmath=True)
def kernel(
    output: AudioArray, 
    state_f32: AudioArray, 
    state_i64: IntArray, 
    notes: AudioArray, 
    sample_rate: int{constants}{buffers}
):
{textwrap.indent(proc_code, "    ")}
    """
    return NodeCode(
        code=code,
        state_vars_f32=state_vars_f32,
        state_vars_i64=state_vars_i64,
        state_vars_buffer=state_vars_buffer,
        const_vars=const_vars,
    )


def compile_node(node: AudioNode) -> tuple[Callable, NodeCode]:
    code = get_node_code(node)
    return compile_code_to_module(code.code).kernel, code

