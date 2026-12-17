from tests.base import *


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
