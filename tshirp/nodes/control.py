from .base import *


class NoteOn(AudioNode):

    def __init__(
            self,
    ):
        super().__init__()

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        return f"{self.output_name} = notes[channel, frame, 0]"


class NoteFreq(AudioNode):

    def __init__(
            self,
    ):
        super().__init__()

    def state_vars(self) -> dict[str, VariableType]:
        return {
            f"note_freq_{self.id}": 0.,
            #f"note_freq_state_{self.id}": 0,
        }

    def gen_code(self, lookup: "set[AudioNode]") -> str:
        lookup.add(self)
        freq_state = f"note_freq_{self.id}"
        #state_name = f"note_freq_state_{self.id}"
        return f"""
if notes[channel, frame, 0] > 0.:
    {freq_state} = notes[channel, frame, 1]
{self.output_name} = {freq_state}
""".strip()