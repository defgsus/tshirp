from tests.base import *


class TestKernel(TestBase):

    def test_kernel_second(self):
        node = Sin(1.)
        kernel = AudioKernel(node)
        for i in range(10):
            kernel.generate(kernel.block_size)
        self.assertEqual(
            kernel.block_size * 10 / kernel.sample_rate,
            kernel.second,
        )

    def test_kernel_generate_blocksize_limit(self):
        kernel = AudioKernel(Sin(1))
        with self.assertRaises(AssertionError, msg=f"frames must be <= block_size {kernel.block_size}, got 10000"):
            kernel.generate(10000)

    def test_kernel_generate_clip(self):
        kernel = AudioKernel(Pulse(24000) * 2. - 1)
        self.assert_audio_equal(
            [1, -1] * 5,
            kernel.generate(10),
        )

    def test_kernel_generate_no_clip(self):
        kernel = AudioKernel(Pulse(24000) * 4 - 2)
        self.assert_audio_equal(
            [2, -2] * 5,
            kernel.generate(10, clip=False),
            )
