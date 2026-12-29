from tests.base import *
import tshirp.functions as F


class TestFunctions(TestBase):

    def test_function_repr(self):
        self.assertEqual(
            "Interpolation(type='quintic')",
            repr(F.Interpolation("quintic"))
        )

    def test_function_name(self):
        class F1(F.FunctionBase):
            pass

        class F2(F.FunctionBase):
            pass

        unused = F.Interpolation("linear")

        f1a = F1()
        f1b = F1(some="value")
        f2a = F2()
        f2b = F2(some="value")
        f2c = F2(some="value")
        f2d = F2(some="other value")

        self.assertEqual("f1_1", f1a.name)
        self.assertEqual("f1_2", f1b.name)
        self.assertEqual("f2_1", f2a.name)
        self.assertEqual("f2_2", f2b.name)
        self.assertEqual("f2_2", f2c.name)
        self.assertEqual("f2_3", f2d.name)

    def test_function_interpolation_invalid_type(self):
        with self.assertRaises(ValueError):
            F.Interpolation("unknown")(0.)
