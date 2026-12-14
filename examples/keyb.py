import os
import sys
import tty
import time
import select
import termios
from os import chmod
from typing import Generator

from tshirp import *


KEYS = "ysxdcvgbhnjmq2w3er5t6z7ui9o0p"


def instrument_1() -> AudioNode:
    with NoteOn():
        f = NoteFreq()

        fb = Feedback()
        node = Oscillator(f, phase=fb * .3 * AD(1, 3, exp=5))
        fb.set_input(node)

        node = Filter(node, freq=f * 3) * AD(0.01, 4., exp=6)

    return node * .2


def instrument_2() -> AudioNode:
    with NoteOn():
        f = NoteFreq()

        vibra = Oscillator(5 + 7 * Random(seed=23 + Channel())) * (.1 + AD(3, 3))
        node = HarmonicSaw(f/4 + vibra)
        node += HarmonicSquare(f + vibra, phase=.3*node)
        node = Filter(
            node,
            freq=f * (.05 + 2 * AD(3, 3, exp=5)),
            reso=.5
        )
        node *= AD(0.5, 6., exp=6)

    return node * .2


class Synth:

    def __init__(self):
        self.engine = AudioEngine(instrument_1(), instrument_2(), num_channels=32)
        self.octave = 4
        self.instrument = 0
        self.recording = False
        self.recording_start_sample = -1
        self.recording_end_sample = -1
        self.recorded_notes: list[tuple[int, int, int]] = []
        self.playing = False
        self.playback_start_sample = 0

    def print_status(self, go_up: bool = True):
        if go_up:
            print("\033[A\033[A", end="")
        if not self.recording:
            rec_string = "start recording on next note"
        else:
            if self.recording_start_sample == -1:
                rec_string = "recording starts on next note"
            else:
                rec_string = "stop recording"
        print(
            f" F1: {rec_string}"
            f" | F2: {f'playback ({len(self.recorded_notes)} notes)' if not self.playing else 'stop'}"
            f" | Esc: Quit                   "
            f"\n +/-: octave {self.octave}"
            f" | Tab: instrument {self.instrument + 1}           "
        )

    def on_key(self, key: str):
        if key in KEYS:
            note = KEYS.index(key) + 12 * self.octave
            pos = self.engine.position
            self.engine.note_on(pos, note, node_idx=self.instrument)
            if self.recording:
                if self.recording_start_sample == -1:
                    self.recording_start_sample = pos
                    self.print_status()
                self.recorded_notes.append((pos, note, self.instrument))

        elif key in "+-":
            self.octave = max(0, min(8, self.octave + (1 if key == "+" else -1)))
            self.print_status()

        elif key == "\x1bOP": # F1
            if not self.recording:
                self.recording = True
                self.recording_start_sample = -1
                self.recorded_notes.clear()
                self.playing = False
            else:
                self.recording = False
                self.recording_end_sample = self.engine.position
                if self.recorded_notes:
                    self.playing = True
                    self.schedule_playback_notes()
            self.print_status()

        elif key == "\x1bOQ": # F2
            if not self.recording:
                if not self.playing:
                    if self.recorded_notes:
                        self.playing = True
                        self.schedule_playback_notes()
                else:
                    self.playing = False
                self.print_status()

        elif key == "\t":
            self.instrument = (self.instrument + 1) % len(self.engine.nodes)
            self.print_status()
        #else:
        #    print(repr(key))

    def on_idle(self):
        if self.playing:
            pos = self.engine.position - self.playback_start_sample
            if pos >= self.recording_end_sample - self.recording_start_sample:
                self.schedule_playback_notes()
        time.sleep(0.001)

    def schedule_playback_notes(self):
        """
        Schedule the whole recording at once
        """
        self.playback_start_sample = self.engine.position
        for pos, note, inst in self.recorded_notes:
            pos = pos - self.recording_start_sample + self.playback_start_sample
            self.engine.note_on(pos, note, node_idx=inst)


def yield_keys(timeout: float = 0.0) -> Generator[str, None, None]:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while True:
            seq = b""
            while select.select([fd], [], [], timeout)[0]:
                seq += os.read(fd, 1)
                if not seq.startswith(b"\x1b"):
                    break

            yield seq.decode(errors="ignore")

    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def main():
    print("""
│ │s││d│ │ │g││h││j│ │ │2││3│ │ │5││6││7│ │ │9││0│ │ 
│ └┬┘└┬┘ │ └┬┘└┬┘└┬┘ │ └┬┘└┬┘ │ └┬┘└┬┘└┬┘ │ └┬┘└┬┘ │
│ y│ x│ c│ v│ b│ n│ m│ q│ w│ e│ r│ t│ z│ u│ i│ o│ p│
└──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘""")

    synth = Synth()
    synth.print_status(go_up=False)
    try:
        synth.engine.start()
        for key in yield_keys():
            if key == "\x1b":
                break
            elif key:
                synth.on_key(key)

            synth.on_idle()

    except KeyboardInterrupt:
        pass
    finally:
        synth.engine.stop()


if __name__ == "__main__":
    main()
