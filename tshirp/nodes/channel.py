from .base import AudioNode


class Channel(AudioNode):
    """
    Represents the current channel as number
    """
    def __call__(self):
        self.output = self.channel


class NumChannels(AudioNode):
    """
    Represents the current number of channels as number
    """
    def __call__(self):
        self.output = self.num_channels
