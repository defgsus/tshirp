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

    def test_call_args(self):
        node = SomeFuncNode()
        self.assert_node_code(node, """
        x_1 = sample_rate
        output_1 = x_1
        """)