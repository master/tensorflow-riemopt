import tensorflow as tf

from tensorflow_riemopt.manifolds.manifold import Manifold
from tensorflow_riemopt.manifolds import utils


@tf.keras.utils.register_keras_serializable(package="tensorflow_riemopt")
class DoublyStochastic(Manifold):
    """Manifold of doubly stochastic matrices endowed with the Fisher
    information metric. The manifold is the relative interior of the Birkhoff
    polytope, the set of square matrices with positive entries whose rows and
    columns sum to one.

    Projection and retraction operations are implemented using the iterative
    Sinkhorn-Knopp algorithm.

    Douik, Ahmed, and Babak Hassibi. "Manifold optimization over the set of
    doubly stochastic matrices: A second-order geometry." IEEE Transactions on
    Signal Processing 67.22 (2019): 5761-5774.

    """

    name = "Doubly Stochastic"
    ndims = 2

    def __init__(self, num_iter=100):
        """Instantiate the manifold of doubly stochastic matrices.

        Args:
          num_iter: number of Sinkhorn-Knopp iterations to perform.
        """
        self.num_iter = num_iter
        super().__init__()

    def __repr__(self):
        return "{} (num_iter={}, ndims={}) manifold".format(
            self.name, self.num_iter, self.ndims
        )

    def get_config(self):
        return {"num_iter": self.num_iter}

    def _check_shape(self, shape):
        return shape[-2] == shape[-1]

    def _check_point_on_manifold(self, x, atol, rtol):
        row_sums = tf.reduce_sum(x, axis=-1)
        col_sums = tf.reduce_sum(x, axis=-2)
        return (
            tf.reduce_all(x > 0)
            & utils.allclose(row_sums, tf.ones_like(row_sums), atol, rtol)
            & utils.allclose(col_sums, tf.ones_like(col_sums), atol, rtol)
        )

    def _check_vector_on_tangent(self, x, u, atol, rtol):
        row_sums = tf.reduce_sum(u, axis=-1)
        col_sums = tf.reduce_sum(u, axis=-2)
        return utils.allclose(
            row_sums, tf.zeros_like(row_sums), atol, rtol
        ) & utils.allclose(col_sums, tf.zeros_like(col_sums), atol, rtol)

    def dist(self, x, y, keepdims=False):
        raise NotImplementedError

    def inner(self, x, u, v, keepdims=False):
        return tf.reduce_sum(u * v / x, axis=[-2, -1], keepdims=keepdims)

    def proju(self, x, u):
        row_sums = tf.reduce_sum(u, axis=-1, keepdims=True)
        col_sums = utils.transposem(tf.reduce_sum(u, axis=-2, keepdims=True))
        eye = tf.eye(
            tf.shape(x)[-1], batch_shape=tf.shape(x)[:-2], dtype=x.dtype
        )
        alpha = tf.linalg.pinv(eye - x @ utils.transposem(x)) @ (
            row_sums - x @ col_sums
        )
        beta = col_sums - utils.transposem(x) @ alpha
        return u - (alpha + utils.transposem(beta)) * x

    def egrad2rgrad(self, x, u):
        return self.proju(x, u * x)

    def projx(self, x):
        x = tf.maximum(tf.abs(x), utils.get_eps(x))
        for _ in range(self.num_iter):
            x = x / tf.reduce_sum(x, axis=-1, keepdims=True)
            x = x / tf.reduce_sum(x, axis=-2, keepdims=True)
        return x

    def exp(self, x, u):
        raise NotImplementedError

    def retr(self, x, u):
        return self.projx(x * tf.math.exp(u / x))

    def log(self, x, y):
        raise NotImplementedError

    def ptransp(self, x, y, v):
        raise NotImplementedError

    def transp(self, x, y, v):
        return self.proju(y, v)

    def geodesic(self, x, u, t):
        raise NotImplementedError
