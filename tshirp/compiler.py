import dataclasses
import hashlib
import itertools
import sys
import tempfile
import textwrap
import ast
import inspect
import importlib.util
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .functions import FunctionBase
from .nodes import *
from .nodes.base import OutputRef


def node_var_name(node: AudioNode, name: str) -> str:
    return f"{name}_{node.id}"


class CompileError(Exception):
    pass


class CodeRewriter(ast.NodeTransformer):
    def __init__(self, node: AudioNode):
        self.node = node
        self.node_globals = self.node._annotations(Global)
        self.node_params = self.node._annotations(Parameter)
        self.node_states = self.node._annotations(State)
        self.node_consts = self.node._annotations(Constant)
        self.node_const_vars = {
            name: getattr(self.node, name)
            for name in self.node._annotations(ConstantVar)
        }
        self.state_variables: dict[str, int | float] = {}
        self.function_calls: set[FunctionBase] = set()

    def var_name(self, n: str):
        if n in self.node_globals:
            return n
        return node_var_name(self.node, n)

    def visit_Attribute(self, node: ast.Attribute):
        self.generic_visit(node)
        if not (isinstance(node.value, ast.Name) and node.value.id == "self"):
            return node

        name = node.attr
        value = getattr(self.node, name, None)
        is_write = isinstance(node.ctx, ast.Store)

        if isinstance(self.node, Input) and name == "input":
            return ast.Name(id="audio_input", ctx=ast.Load())

        elif name in self.node_const_vars:
            if is_write:
                raise CompileError(f"Cannot assign to ConstantVar self.{name}")
            return ast.Constant(self.node_const_vars[name])

        elif isinstance(value, AudioNode):
            if is_write:
                raise CompileError(f"Cannot assign to input self.{name}")
            return ast.Name(id=value.output_name, ctx=ast.Load())

        elif isinstance(value, OutputRef):
            return ast.Name(id=node_var_name(value.node, value.name), ctx=node.ctx)

        elif isinstance(value, FunctionBase):
            self.function_calls.add(value)
            return ast.Name(id=value.name, ctx=ast.Load())

        else:
            if name in self.node_params:
                if is_write:
                    raise CompileError(f"Cannot assign to parameter self.{name}")
                return ast.Constant(value)

            var_name = self.var_name(name)
            if name in self.node_states:
                self.state_variables[var_name] = value

            return ast.copy_location(
                ast.Name(id=var_name, ctx=node.ctx),
                node,
            )

    def visit_Expr(self, node: ast.Expr):
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
            # inline code from method calls
            if node.value.func.value.id == "self":
                func_name = node.value.func.attr
                if hasattr(node.value, "args") and any(node.value.args):
                    raise CompileError(f"Sorry, only calls to self.{func_name}() without arguments allowed in {self.node}")
                code = get_node_code(self.node, func_name)
                self.state_variables.update(code.state_vars)
                self.function_calls.update(code.function_calls)
                return code.statements

        self.generic_visit(node)
        return node


@dataclasses.dataclass
class NodeCodeAST:
    statements: list[ast.stmt]
    state_vars: dict[str, int | float]
    function_calls: set[FunctionBase]


@dataclasses.dataclass
class KernelCode:
    # the kernel code for numba
    code: str
    # state variables of type float
    state_vars_f32: dict[str, float]
    # state variables of type int
    state_vars_i64: dict[str, int]
    # state variables of type ndarray
    state_vars_buffer: dict[str, np.ndarray]
    # constants
    const_vars: dict[str, Any]
    # has the kernel an Input() node?
    has_input_var: bool
    # NoteVar.name -> index mapping
    note_vars: dict[str, int]
    # NoteVar.name -> default value
    note_vars_defaults: dict[str, int|float|None]
    # list of all Control.name
    control_names: list[str]


def get_node_code(
        node: AudioNode,
        func_name: str = "__call__",
        output_is_state: bool = False,
) -> NodeCodeAST:
    statements = node._ast_statements()
    state_vars = {}

    function_calls = set()
    if not statements:
        src = textwrap.dedent(inspect.getsource(getattr(type(node), func_name)))
        rewriter = CodeRewriter(node)
        fn = ast.parse(src).body[0]
        fn = rewriter.visit(fn)
        state_vars = rewriter.state_variables
        function_calls = rewriter.function_calls

        statements.extend(fn.body)

    if output_is_state:
        state_vars[node.output_name] = getattr(node, "output", 0.)

    return NodeCodeAST(
        statements=statements,
        state_vars=state_vars,
        function_calls=function_calls,
    )


def get_function_def(func: FunctionBase) -> str:
    sig = inspect.signature(func.__call__)
    # quick hack: __call__ returns code as string
    body = func(**{
        n: None
        for n, p in sig.parameters.items()
    })
    return f"""
def {func.name}({sig.format()[1:-1]}):
{textwrap.indent(body, " "*4)}
""".strip()


def _collect_nodes(node: AudioNode, nodes: list[AudioNode], seen: set[AudioNode]):
    if node in seen:
        return
    seen.add(node)

    for v in node.parents():
        _collect_nodes(v, nodes, seen)

    nodes.append(node)


def collect_nodes(output_node: AudioNode) -> list[AudioNode]:
    nodes: list[AudioNode] = []
    seen = set()
    _collect_nodes(output_node, nodes, seen)
    return nodes


def get_kernel_code(output_node: AudioNode) -> KernelCode:
    nodes = collect_nodes(output_node)
    output_is_state = any(isinstance(n, Feedback) for n in nodes)

    state_vars: dict[str, VariableType] = {}
    const_vars: dict[str, Any] = {}
    has_input_var = False
    node_statements: dict[str, list[ast.stmt]] = {}
    function_calls: set[FunctionBase] = set()

    # map Control.name to Control.index
    control_names: list[str] = sorted(set(
        node.name for node in nodes
        if isinstance(node, Control)
    ))
    for node in nodes:
        if isinstance(node, Control):
            node.index = control_names.index(node.name)

    # collect all NoteVar names and assign indices
    note_var_set: set[str] = set()
    for node in nodes:
        if isinstance(node, NoteVar):
            note_var_set.add(node.name)

    note_vars: dict[str, int] = {
        name: i + 1  # 0 is note-on/velocity
        for i, name in enumerate(sorted(note_var_set))
    }
    note_vars_defaults: dict[str, int|float] = {}

    for node in nodes:
        if isinstance(node, NoteVar):
            node._index = note_vars[node.name]
            # and store default values
            if node.default is not None:
                if node.name in note_vars_defaults and note_vars_defaults != node.default:
                    raise CompileError(
                        f"NodeVar({node.name!r}) has conflicting defaults"
                        f": {note_vars_defaults[node.name]} and {node.default}"
                    )
                note_vars_defaults[node.name] = node.default

    # fetch ast statements, state vars and const vars
    for node in nodes:
        code = get_node_code(node, output_is_state=output_is_state)
        node_statements[f"{node.__class__.__name__} {node.id}"] = code.statements
        function_calls |= code.function_calls

        for name, value in code.state_vars.items():
            if name in state_vars: # pragma nocover
                # this can not really happen, state_vars are always suffixed with node.id
                raise ValueError(f"Duplicate state variable '{name}' from node {node}")
            state_vars[name] = value

        for name in node._annotations(Constant):
            if isinstance(node, Input) and name == "input":
                has_input_var = True
            else:
                const_vars[node_var_name(node, name)] = getattr(node, name)

    # render required Functions code
    function_defs = [
        f"""
@njit(cache=True, fastmath=True)
{get_function_def(func)}
""".strip()
        for func in sorted(function_calls, key=lambda f: f.name)
    ]

    # separate state vars by type and generate assignment-code
    state_vars_f32: dict[str, float] = {}
    state_vars_i64: dict[str, int] = {}
    state_vars_buffer: dict[str, np.ndarray] = {}
    for name in sorted(state_vars):
        value = state_vars[name]
        if isinstance(value, float):
            state_vars_f32[name] = value
        elif isinstance(value, int):
            state_vars_i64[name] = value
        elif isinstance(value, np.ndarray):
            if name in const_vars: # pragma nocover
                # this can not really happen, const_vars are always suffixed with node.id
                raise CompileError(f"state variable '{name}' duplicates name in const_vars")
            state_vars_buffer[name] = value
        elif isinstance(value, OutputRef): # catch case of Feedback when output is state
            state_vars_f32[name] = 0.
        else:
            raise CompileError(f"Invalid type for state variable '{name}': {type(value).__name__}")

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

    proc_code = []
    for node_name, stmts in node_statements.items():
        module = ast.Module(body=stmts, type_ignores=[])
        ast.fix_missing_locations(module)
        proc_code.append(f"\n# {node_name}")
        proc_code.append(ast.unparse(module))
    proc_code = "\n".join(proc_code)

    out_expr = ast.fix_missing_locations(ast.Expression(
        ast.Name(id=output_node.output_name, ctx=ast.Load())
    ))
    out_expr = ast.unparse(out_expr)

    proc_code = textwrap.dedent(f"""
num_channels, num_frames = output.shape
for channel in range(num_channels):
{textwrap.indent(state_in_code, " " * 4)}
    for frame in range(num_frames):
        current_sample = frame_start_sample + frame;
        current_second = current_sample / sample_rate;
{textwrap.indent(proc_code, " " * 8)}

        # final output
        output[channel, frame] = {out_expr}
{textwrap.indent(state_out_code, "    ")}
""").strip()

    constants = ""
    buffers = ""
    if const_vars:
        constants = ",\n" + textwrap.indent("\n".join(f"{v}," for v in sorted(const_vars.keys())), "    ")
    if state_vars_buffer:
        buffers = ",\n" + textwrap.indent("\n".join(f"{v}_ch," for v in sorted(state_vars_buffer.keys())), "    ")
    extra_params = f"{constants}{buffers}"

    if has_input_var:
        extra_params = f",\n    audio_input: AudioArray"

    extra_params = extra_params.replace(",,", ",")

    code = f"""
import numpy
import numpy as np
import numpy.typing as npt
from numba import njit

AudioArray = npt.NDArray[np.float32]
IntArray = npt.NDArray[np.int64]

{"\n\n".join(function_defs)}

@njit(cache=True, fastmath=True)
def kernel(
    output: AudioArray, 
    state_f32: AudioArray, 
    state_i64: IntArray, 
    notes: AudioArray,
    controls: AudioArray,
    frame_start_sample: int,
    sample_rate: int{extra_params}
):
{textwrap.indent(proc_code, "    ")}
    """.strip()
    return KernelCode(
        code=code,
        state_vars_f32=state_vars_f32,
        state_vars_i64=state_vars_i64,
        state_vars_buffer=state_vars_buffer,
        const_vars=const_vars,
        has_input_var=has_input_var,
        note_vars=note_vars,
        note_vars_defaults=note_vars_defaults,
        control_names=control_names,
    )


def compile_code_to_module(
        src: str,
        path: str | Path = Path(tempfile.gettempdir()) / "tshirp-cache",
):
    h = hashlib.sha1(src.encode()).hexdigest()[:32]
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
    except: # pragma nocover
        sys.modules.pop(module_name, None)
        raise


def compile_node(node: AudioNode) -> tuple[Callable, KernelCode]:
    code = get_kernel_code(node)
    return compile_code_to_module(code.code).kernel, code

