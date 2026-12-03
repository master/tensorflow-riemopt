import tensorflow as tf

from absl.testing import parameterized
from tensorflow.python.keras import combinations

from tensorflow_riemopt.manifolds.test_invariants import TestInvariants
from tensorflow_riemopt.manifolds.symmetric_positive import SPDAffineInvariant
from tensorflow_riemopt.manifolds.symmetric_positive import SPDBuresWasserstein
from tensorflow_riemopt.manifolds.symmetric_positive import SPDLogEuclidean
from tensorflow_riemopt.manifolds.symmetric_positive import SPDLogCholesky


@combinations.generate(
    combinations.combine(
        mode=["graph", "eager"],
        manifold=[SPDAffineInvariant()],
        shape=[(2, 3, 3), (3, 3)],
        dtype=[tf.float32, tf.float64],
    )
)
class SPDAffineInvariantTest(tf.test.TestCase, parameterized.TestCase):
    test_random = TestInvariants.check_random

    test_config = TestInvariants.check_config

    test_inner = TestInvariants.check_inner

    test_proj = TestInvariants.check_proj

    test_egrad2rgrad = TestInvariants.check_egrad2rgrad

    test_exp_log_inverse = TestInvariants.check_exp_log_inverse

    test_transp_retr = TestInvariants.check_transp_retr

    test_ptransp_inverse = TestInvariants.check_ptransp_inverse

    test_geodesic = TestInvariants.check_geodesic


@combinations.generate(
    combinations.combine(
        mode=["graph", "eager"],
        manifold=[SPDLogCholesky()],
        shape=[(2, 3, 3), (3, 3)],
        dtype=[tf.float32, tf.float64],
    )
)
class SPDLogCholeskyTest(tf.test.TestCase, parameterized.TestCase):
    test_random = TestInvariants.check_random

    test_config = TestInvariants.check_config

    test_dist = TestInvariants.check_dist

    test_dist_grad = TestInvariants.check_dist_grad

    test_inner = TestInvariants.check_inner

    test_proj = TestInvariants.check_proj

    test_egrad2rgrad = TestInvariants.check_egrad2rgrad

    test_exp_log_inverse = TestInvariants.check_exp_log_inverse

    test_transp_retr = TestInvariants.check_transp_retr

    test_ptransp_inverse = TestInvariants.check_ptransp_inverse

    test_geodesic = TestInvariants.check_geodesic


@combinations.generate(
    combinations.combine(
        mode=["graph", "eager"],
        manifold=[SPDLogEuclidean()],
        shape=[(2, 3, 3), (3, 3)],
        dtype=[tf.float32, tf.float64],
    )
)
class SPDLogEuclideanTest(tf.test.TestCase, parameterized.TestCase):
    test_random = TestInvariants.check_random

    test_config = TestInvariants.check_config

    test_dist = TestInvariants.check_dist

    test_dist_grad = TestInvariants.check_dist_grad

    test_inner = TestInvariants.check_inner

    test_proj = TestInvariants.check_proj

    test_egrad2rgrad = TestInvariants.check_egrad2rgrad

    test_exp_log_inverse = TestInvariants.check_exp_log_inverse

    test_transp_retr = TestInvariants.check_transp_retr

    test_ptransp_inverse = TestInvariants.check_ptransp_inverse

    test_geodesic = TestInvariants.check_geodesic


@combinations.generate(
    combinations.combine(
        mode=["graph", "eager"],
        manifold=[SPDBuresWasserstein()],
        shape=[(2, 3, 3), (3, 3)],
        dtype=[tf.float32, tf.float64],
    )
)
class SPDBuresWassersteinTest(tf.test.TestCase, parameterized.TestCase):
    test_random = TestInvariants.check_random

    test_config = TestInvariants.check_config

    test_dist_grad = TestInvariants.check_dist_grad

    test_inner = TestInvariants.check_inner

    test_proj = TestInvariants.check_proj

    test_egrad2rgrad = TestInvariants.check_egrad2rgrad

    test_transp_retr = TestInvariants.check_transp_retr

    test_geodesic = TestInvariants.check_geodesic


@combinations.generate(
    combinations.combine(
        mode=["graph", "eager"],
        manifold=[SPDAffineInvariant()],
        shape=[(2, 3, 3), (3, 3)],
        dtype=[tf.float64],
    )
)
class SPDAffineInvariantFloat64Test(tf.test.TestCase, parameterized.TestCase):
    test_dist = TestInvariants.check_dist

    test_dist_grad = TestInvariants.check_dist_grad


@combinations.generate(
    combinations.combine(
        mode=["graph", "eager"],
        manifold=[SPDBuresWasserstein()],
        shape=[(2, 3, 3), (3, 3)],
        dtype=[tf.float64],
    )
)
class SPDBuresWassersteinFloat64Test(tf.test.TestCase, parameterized.TestCase):
    test_dist = TestInvariants.check_dist

    test_pairmean = TestInvariants.check_pairmean


@combinations.generate(
    combinations.combine(
        mode=["graph", "eager"],
        manifold=[SPDAffineInvariant(), SPDLogCholesky(), SPDLogEuclidean()],
        shape=[(2, 3, 3), (3, 3)],
        dtype=[tf.float64],
    )
)
class SPDFloat64Test(tf.test.TestCase, parameterized.TestCase):
    test_ptransp_inner = TestInvariants.check_ptransp_inner

    test_pairmean = TestInvariants.check_pairmean
