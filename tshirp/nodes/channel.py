from .base import AudioNode


class Channel(AudioNode):
    """
    Represents the current channel as number
    """
    def gen_code(self, lookup: set[AudioNode]) -> str:
        return f"{self.output_name} = channel"


class NumChannels(AudioNode):
    """
    Represents the current number of channels as number
    """
    def gen_code(self, lookup: set[AudioNode]) -> str:
        return f"{self.output_name} = num_channels"
