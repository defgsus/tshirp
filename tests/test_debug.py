from tests.base import *


class TestDebug(TestBase):

    def test_log(self):
        node = Sin(1.)
        node = Log(node, 48000)

        fp = io.StringIO()
        with contextlib.redirect_stdout(fp):
            self.generate(node, 48000)
        output = fp.getvalue()

        self.assertTrue(
            output.startswith("min: -1.0 max: 1.0 av: 3.565"),
            f"\nGot: {output}"
        )
