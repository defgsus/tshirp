

def midi_to_freq(note: int, a4: float = 440.) -> float:
    return a4 * (2 ** ((max(0, min(127, note)) - 69) / 12.0))
