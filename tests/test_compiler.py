import inspect

from tests.base import *
from tshirp import compiler


class SomeFuncNode(AudioNode):
    x: State

    def __init__(self, x: AudioArg = 1.):
        super().__init__()
        self.x = x

    def __call__(self):
        self.x = self.sample_rate
        self.some_func()

    def some_func(self):
        self.output = self.x


class TestCompiler(TestBase):

    def test_compiler_no_write_input(self):
        class MyNode(AudioNode):
            input: Parameter
            def __init__(self, input: AudioArg):
                super().__init__()
                self.input = input
            def __call__(self):
                self.input = .5

        with self.assertRaises(CompileError, msg="Cannot assign to input self.input"):
            self.kernel_code(MyNode(Sin(1)))

        with self.assertRaises(CompileError, msg="Cannot assign to parameter self.input"):
            self.kernel_code(MyNode(1.))

    def test_compiler_no_write_constantvar(self):
        class MyNode(AudioNode):
            CONST1: ConstantVar = 1

            def __call__(self):
                self.CONST1 = 3

        with self.assertRaises(CompileError, msg="Cannot assign to ConstantVar self.CONST1"):
            self.kernel_code(MyNode())

    def test_compiler_invalid_state_type(self):
        class MyNode(AudioNode):
            state: State
            def __init__(self):
                super().__init__()
                self.state = "string"

            def __call__(self):
                self.output = len(self.state)

        with self.assertRaises(CompileError, msg="Invalid type for state variable 'state': str"):
            self.kernel_code(MyNode())

    def test_sub_call(self):
        node = SomeFuncNode()
        self.assert_node_code(node, """
        x_1 = sample_rate
        output_1 = x_1
        """)

    def test_sub_call_local_vars(self):
        class MyNode(AudioNode):

            def __call__(self):
                f = np.random.uniform(-1., 1.)
                self.calc_output()

            def calc_output(self):
                self.output = f

        node = MyNode()
        self.assert_node_code(node, """
        f = np.random.uniform(-1.0, 1.0)
        output_1 = f
        """)

    def test_sub_call_no_args(self):
        class MyNode(AudioNode):

            def __call__(self):
                self.calc_output(3)

            def calc_output(self, x: int):
                self.output = x

        node = MyNode()
        with self.assertRaises(CompileError):
            AudioKernel(node)

    def test_compiler_constantvar(self):
        class MyNode(AudioNode):
            CONST1: ConstantVar = 1
            CONST2: ConstantVar = 2.

            def __call__(self):
                self.output = self.CONST1 + self.CONST2

        node = MyNode()
        code = self.kernel_code(node)
        self.assertIn(
            f"{node.output_name} = 1 + 2.0",
            code,
        )

    def test_node_annotations_global(self):
        node = Sin(1)
        self.assertIn(
            "sample_rate",
            node._annotations(Global)
        )

    def test_node_annotations_param(self):
        node = Sin(1)
        self.assertEqual(
            ["freq", "phase"],
            node._annotations(Parameter)
        )