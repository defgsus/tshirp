import io

from tests.base import *


class TestEngine(TestBase):

    def test_engine_benchmark(self):
        engine = AudioEngine(Sin(1.))
        fp = io.StringIO()
        with contextlib.redirect_stdout(fp):
            engine.benchmark(128)
        output = fp.getvalue()
        self.assertIn(f"block_size={engine.block_size}", output)
        self.assertIn(f"sample_rate={engine.sample_rate}", output)
        self.assertIn("samples per second:", output)

    def test_engine_volume(self):
        engine = AudioEngine(Sin(1), volume=.33)
        output = engine.generate(1.)
        self.assertEqual(.33, output.max())
        self.assertEqual(-.33, output.min())

    def test_engine_generate_frames_param(self):
        engine = AudioEngine(Sin(1))
        with self.assertRaises(TypeError):
            engine.generate("x")

    def test_engine_position(self):
        engine = AudioEngine(Sin(1))
        engine.generate(10000)
        self.assertEqual(10000, engine.position)
        self.assertEqual(10000 / engine.sample_rate, engine.second)

    def test_engine_two_nodes(self):
        engine = AudioEngine(
            Sin(1.) * .5,
            Sin(2.) * .5,
        )
        output = engine.generate(engine.sample_rate)
        self.assertEqual((engine.sample_rate, 1), output.shape)
        self.assertEqual(engine.sample_rate, engine.position)
        self.assert_audio(output, [
            "................................................................................",
            "........########................................................................",
            "......###......###..............................................................",
            ".....##..........###............................................................",
            "...###.............##...........................................................",
            "..##................###.........................................................",
            ".##...................##........................................................",
            "##.....................###...............############...........................",
            "#........................###..........####..........###........................#",
            "...........................############...............###.....................##",
            "........................................................##...................##.",
            ".........................................................###................##..",
            "...........................................................##.............###...",
            "............................................................###..........##.....",
            "..............................................................###......###......",
            "................................................................########........",
            "................................................................................",
        ])

    def test_engine_two_nodes_correct_num_channels(self):
        with self.assertRaises(ValueError):
            AudioEngine(
                Sin(1),
                Sin(2),
                num_channels=[2, 2, 2]
            )
