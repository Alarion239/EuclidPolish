"""The Muon optimizer for convolution kernels, with Adam for everything else.

Adam scales every weight by the size of its own gradient. Muon (Jordan et al. 2024) treats a kernel as one
matrix and takes a step of the same length along all its singular directions, so that directions with small
gradients also learn. The kernel of shape ``(h, w, in, out)`` becomes the matrix ``(out, h * w * in)``.

Muon needs a step size of its own. Here its steps have the root mean square :data:`MUON_RMS` times the
learning rate, about that of Adam (Liu et al. 2025, arXiv:2502.16982), so both take the same schedule.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import tensorflow as tf
from tf_keras.optimizers import Adam

#: Weight of the past in the average of the gradients, per step.
MUON_MOMENTUM = 0.95
#: Root mean square of a step of a kernel, in units of the learning rate, if all singular values are 1.
MUON_RMS = 0.2

# Odd polynomial that brings singular values between 0 and 1 close to 1 within a few rounds; the usual choice.
_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
_ROUNDS = 5


def _sides(x: tf.Tensor | tf.Variable) -> tuple[int, ...]:
    """Its shape, which must be known."""
    return tuple(int(n or 0) for n in x.shape)


def orthogonalized(matrices: tf.Tensor) -> tf.Tensor:
    """Return matrices with the same singular directions and all singular values near 1.

    Parameters
    ----------
    matrices : tf.Tensor of float32, shape (N, rows, columns)
        Of any size: each is divided by its norm first.
    """
    _, rows, columns = _sides(matrices)
    wide = rows <= columns
    x = matrices if wide else tf.linalg.matrix_transpose(matrices)
    x = x / (tf.norm(x, axis=(1, 2), keepdims=True) + 1e-30)
    first, third, fifth = _COEFFICIENTS
    for _ in range(_ROUNDS):
        square = tf.matmul(x, x, transpose_b=True)
        x = first * x + tf.matmul(third * square + fifth * tf.matmul(square, square), x)
    return x if wide else tf.linalg.matrix_transpose(x)


def _is_kernel(variable: tf.Variable) -> bool:
    return variable.shape.rank == 4


class Muon(Adam):
    """Muon for the variables with four axes, Adam for the others.

    Its variables are those of Adam: a kernel keeps its momentum where Adam keeps the mean of the gradients.
    """

    def apply_gradients(self, grads_and_vars: Iterable[tuple[tf.Tensor, tf.Variable]], *args, **kwargs):
        """Take one step; every variable needs a gradient."""
        pairs = list(grads_and_vars)
        with tf.init_scope():
            self.build([variable for _, variable in pairs])
        gradients = [gradient for gradient, _ in pairs]
        kernels = [i for i, (_, variable) in enumerate(pairs) if _is_kernel(variable)]
        for i, direction in zip(kernels, self._directions([pairs[i] for i in kernels]), strict=True):
            gradients[i] = direction
        # ``update_step`` gets the direction of a kernel in place of its gradient.
        return super().apply_gradients(
            [(gradient, variable) for gradient, (_, variable) in zip(gradients, pairs, strict=True)],
            *args, **kwargs)

    def update_step(self, gradient: tf.Tensor, variable: tf.Variable) -> None:
        """Move one variable."""
        if _is_kernel(variable):
            variable.assign_sub(tf.cast(self.learning_rate, variable.dtype) * gradient)
        else:
            super().update_step(gradient, variable)

    def _directions(self, pairs: Sequence[tuple[tf.Tensor, tf.Variable]]) -> list[tf.Tensor]:
        """Update the momenta and return the scaled direction of every kernel.

        Kernels of one shape are done together, because many small products are slow on a GPU.
        """
        averaged = []
        for gradient, variable in pairs:
            momentum = self._momentums[self._index_dict[self._var_key(variable)]]
            momentum.assign(MUON_MOMENTUM * momentum + gradient)
            averaged.append(gradient + MUON_MOMENTUM * momentum)
        by_shape: dict[tuple[int, ...], list[int]] = {}
        for i, (_, variable) in enumerate(pairs):
            by_shape.setdefault(_sides(variable), []).append(i)
        directions = list(averaged)
        for shape, members in by_shape.items():
            fan_in, out = shape[0] * shape[1] * shape[2], shape[3]
            stack = tf.reshape(tf.stack([averaged[i] for i in members]), (len(members), fan_in, out))
            scale = MUON_RMS * float(max(fan_in, out)) ** 0.5
            stack = tf.reshape(scale * orthogonalized(stack), (len(members), *shape))
            for k, i in enumerate(members):
                directions[i] = stack[k]
        return directions
