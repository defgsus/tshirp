
from .base import *


class Feedback(AudioNode):
    input: Parameter
    value: State

    def __init__(
            self,
            input: AudioNode|None = None
    ):
        super().__init__()
        self.input: AudioNode|None = input
        self.value = 0.
        if self.input:
            self.set_input(self.input)

    def set_input(self, node: AudioNode):
        from ..compiler import node_var_name
        self.input = node
        self.input._add_output_state(node_var_name(self, "value"))

    def __call__(self):
        self.output = self.value
