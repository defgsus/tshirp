from wcwidth import width

from tests.base import *


class TestMath(TestBase):

    def test_op1(self):
        one = Pulse(1)
        self.assert_sample(-1, -one)
        self.assert_sample(1, abs(-one))
        self.assert_sample(1, round(one*.6))
        self.assert_sample(.67, round(one*.666, 2))

    def test_op2(self):
        one = Pulse(1)
        self.assert_sample(1, one)
        self.assert_sample(2, one + 1)
        self.assert_sample(-1, one - 2)
        self.assert_sample(3, one * 3)
        self.assert_sample(.5, one / 2)
        self.assert_sample(.4, one % .6)
        self.assert_sample(8, (one+1) ** 3)

    def test_op2_rev(self):
        one = Pulse(1)
        self.assert_sample(2, 1 + one)
        self.assert_sample(0, 1 - one)
        self.assert_sample(3, 3 * one)
        self.assert_sample(.5, 1 / (1+one))
        self.assert_sample(.1, 1.1 % one)
        self.assert_sample(9, 3 ** (1+one))

    def test_comp(self):
        one = Pulse(1)
        self.assert_sample(1, one == 1)
        self.assert_sample(0, one == 0)
        self.assert_sample(1, one != 0)
        self.assert_sample(1, one > 0)
        self.assert_sample(0, one > 1)
        self.assert_sample(1, one >= 0)
        self.assert_sample(1, one < 2)
        self.assert_sample(0, one < 1)
        self.assert_sample(1, one <= 1)

    def test_comp_rev(self):
        one = Pulse(1)
        self.assert_sample(1, 1 == one)
        self.assert_sample(0, 0 == one)
        self.assert_sample(1, 0 != one)
        self.assert_sample(1, 0 < one)
        self.assert_sample(0, 1 < one)
        self.assert_sample(1, 1 <= one)
        self.assert_sample(1, 2 > one)
        self.assert_sample(0, 1 > one)
        self.assert_sample(1, 1 >= one)

    def test_logic(self):
        one = Pulse(1)
        self.assert_sample(1, one | 1)
        self.assert_sample(1, one | 0)
        self.assert_sample(1, one & 1)
        self.assert_sample(1, one & 1.1)
        self.assert_sample(0, one & .4)
        self.assert_sample(0, one & 0)

    def test_logic_node(self):
        one = Pulse(1)
        zero = one * 0
        self.assert_sample(1, one | one)
        self.assert_sample(1, zero | one)
        self.assert_sample(1, one & one)
        self.assert_sample(0, zero & one)
