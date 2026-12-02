from .base import *


class NoteOn(AudioNode):

    def __init__(
            self,
    ):
        super().__init__()

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        return f"{self.output_name} = 1."
