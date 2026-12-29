from tests.base import *


class TestRepr(TestBase):

    def test_op1_repr(self):
        self.assertEqual(
            "-Sin(freq=23.0, phase=0.0)",
            repr(-Sin(23.)),
        )

    def test_op2_repr(self):
        self.assertEqual(
            "Sin(freq=23.0, phase=0.0) + Sin(freq=42.0, phase=0.0)",
            repr(Sin(23.) + Sin(42.)),
        )

    def test_repr_infinite_loop(self):
        fb = Feedback()
        node = Sin(1.) + fb
        fb.input = node
        self.assertEqual(
            "Sin(freq=1.0, phase=0.0) + Feedback(input=... + ...)",
            repr(node),
        )
