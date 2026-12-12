
from tests.base import *


class TestCount(TestBase):

    def test_count(self):
        node = Count(trigger=OnOff())
        self.assert_audio_equal(
            [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            AudioEngine(node).generate(10, clip=False)
        )
        node = Count(trigger=1-OnOff())
        self.assert_audio_equal(
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 5],
            AudioEngine(node).generate(10, clip=False)
        )

    def test_count_start(self):
        node = Count(trigger=OnOff(), start=3)
        self.assert_audio_equal(
            [4, 4, 5, 5, 6, 6, 7, 7, 8, 8],
            AudioEngine(node).generate(10, clip=False)
        )
        node = Count(trigger=1-OnOff(), start=3)
        self.assert_audio_equal(
            [3, 4, 4, 5, 5, 6, 6, 7, 7, 8],
            AudioEngine(node).generate(10, clip=False)
        )

    def test_count_start_node(self):
        node = Count(trigger=OnOff(), start=Oscillator(0) + 5)
        self.assert_audio_equal(
            [6, 6, 7, 7, 8, 8, 9, 9, 10, 10],
            AudioEngine(node).generate(10, clip=False)
        )

        node = Count(trigger=1-OnOff(), start=Oscillator(0) + 5)
        self.assert_audio_equal(
            [5, 6, 6, 7, 7, 8, 8, 9, 9, 10],
            AudioEngine(node).generate(10, clip=False)
        )
