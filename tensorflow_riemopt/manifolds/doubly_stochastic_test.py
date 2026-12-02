import tensorflow as tf

from absl.testing import parameterized
from tensorflow.python.keras import combinations

from tensorflow_riemopt.manifolds.test_invariants import TestInvariants
from tensorflow_riemopt.manifolds.doubly_stochastic import DoublyStochastic


@combinations.generate(
    combinations.combine(
        mode=["graph", "eager"],
        manifold=[DoublyStochastic()],
        shape=[(2, 4, 4), (4, 4)],
        dtype=[tf.float32, tf.float64],
    )
)
class DoublyStochasticTest(tf.test.TestCase, parameterized.TestCase):
    test_random = TestInvariants.check_random

    test_config = TestInvariants.check_config

    test_inner = TestInvariants.check_inner

    test_proj = TestInvariants.check_proj

    test_egrad2rgrad = TestInvariants.check_egrad2rgrad

    test_transp_retr = TestInvariants.check_transp_retr
