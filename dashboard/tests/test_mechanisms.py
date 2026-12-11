import math
import unittest

from pydantic import ValidationError

from api.mechanisms import Accounting, Clip, CompressionInput, Mask, Noise, accounting, clipping, masking, noise


class MechanismTests(unittest.TestCase):
    def test_bounded_inputs(self):
        with self.assertRaises(ValidationError):
            Clip(vector=[float("nan")],bound=1.0)
        with self.assertRaises(ValidationError):
            CompressionInput(tensors=[[1.0]],sparsity=0.5)
        with self.assertRaises(ValidationError):
            Mask(clients=[[1.0],[2.0,3.0]],weights=[1,2],enabled=True)

    def test_existing_clipping(self):
        result=clipping(Clip(vector=[3.0,4.0],bound=2.0))
        self.assertEqual(result.source,"synthetic_simulation")
        self.assertAlmostEqual(result.original_norm,5)
        self.assertAlmostEqual(result.clipped_norm,2)
        self.assertAlmostEqual(result.scaling,0.4)

    def test_noise_seed(self):
        request=Noise(vector=[0.0,0.0,0.0],bound=2.0,multiplier=0.5,seed=42)
        result=noise(request)
        self.assertEqual(result.noise,noise(request).noise)
        self.assertEqual(result.expected_std,1)

    def test_masked_aggregate(self):
        result=masking(Mask(clients=[[1.0,3.0],[3.0,5.0]],weights=[1,3],enabled=True,seed=42))
        self.assertEqual(result.before,[2.5,4.5])
        self.assertLess(result.cancellation_error,1e-12)

    def test_ideal_accountant(self):
        result=accounting(Accounting(clipping_bound=1.0,noise_multiplier=1.0,weights=[1,1],
                                    releases=1,delta=0.01,observation="trusted_aggregate"))
        self.assertEqual(result.source,"mathematical_illustration")
        self.assertAlmostEqual(result.sensitivity,1)
        self.assertAlmostEqual(result.composed_rho,1)
        self.assertAlmostEqual(result.conditional_epsilon,1+2*math.sqrt(math.log(100)))
