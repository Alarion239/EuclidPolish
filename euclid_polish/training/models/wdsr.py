"""WDSR-A, the network of POLISH and EuclidPOLISH.

It works in stretched space, ``asinh(x / knee)``: the input arrives stretched, and the output is stretched
too, unless a :class:`~euclid_polish.training.models.output_knee.LearnedOutputKnee` at the end turns it into
electrons. The stretch is outside of the graph because

* targets, predictions and gradients then all stay within about 10, while a bright star in electrons would
  dominate them;
* the network has no batch normalization, and the stretch is its preconditioning.
"""

import tensorflow as tf
import tensorflow_probability as tfp
from tf_keras.layers import Add, Concatenate, Conv2D, Input, Lambda
from tf_keras.models import Model

from euclid_polish.training.models.common import ICNR, pixel_shuffle
from euclid_polish.training.models.output_knee import KNEE_MAX_E, KNEE_MIN_E, LearnedOutputKnee

#: Keras policy of the residual blocks under mixed precision: bfloat16 arithmetic, float32 variables.
MIXED_POLICY = "mixed_bfloat16"
#: Side of the kernels of the skip branch. No other kernel has it, which tells the two branches of a
#: checkpoint apart.
SKIP_KERNEL_SIZE = 5


class PrecisionWeightNorm(tfp.layers.weight_norm.WeightNorm):
    """The weight norm of tfp with two changes. Its variables, and so the checkpoints, are the same.

    * The kernel is normalized in float32 and then cast to the type that the wrapped convolution computes in,
      so a bfloat16 convolution does not have its norm taken in bfloat16.
    * With ``eager_init`` the gain ``g`` takes its starting value, the norm of ``v``, when the layer is built.
      The stock layer checks at every call whether it has to do that, with a ``tf.cond`` in every layer.
    """

    def __init__(self, layer, *, eager_init=False, **kwargs):
        super().__init__(layer, data_init=False, **kwargs)
        self.eager_init = bool(eager_init)

    def build(self, input_shape=None):
        super().build(input_shape)
        if self.eager_init:
            self._init_norm()
            self.initialized.assign(True)

    def _compute_weights(self):
        super()._compute_weights()
        self.layer.kernel = tf.cast(self.layer.kernel, self.layer.compute_dtype)

    def call(self, inputs):
        if not self.eager_init:
            return super().call(inputs)
        self._compute_weights()
        return self.layer(inputs)


def initialize_weight_norms(model) -> None:
    """Give every weight norm of ``model`` its starting value now, as its first call would.

    A network built with ``eager_weight_norm_init`` can then take the weights of ``model``. Weight norms that
    have their value are left alone.
    """
    for layer in model.layers:
        if (isinstance(layer, tfp.layers.weight_norm.WeightNorm)
                and not bool(layer.initialized.numpy())):
            layer._init_norm()
            layer.initialized.assign(True)


def conv2d_weightnorm(filters, kernel_size, padding="same", activation=None, *,
                      mixed_precision=False, eager_init=False, **kwargs):
    """Return a convolution with a weight norm.

    With ``mixed_precision`` it computes in bfloat16. Without this and ``eager_init``
    (:class:`PrecisionWeightNorm`) it is the stock layer of tfp.
    """
    if not (mixed_precision or eager_init):
        return tfp.layers.weight_norm.WeightNorm(
            Conv2D(
                filters,
                kernel_size,
                padding=padding,
                activation=activation,
                **kwargs,
            ),
            data_init=False,
        )
    if mixed_precision:
        kwargs["dtype"] = MIXED_POLICY
    conv = Conv2D(filters, kernel_size, padding=padding, activation=activation, **kwargs)
    # A float32 wrapper that does not cast its input: the convolution casts it to the type it computes in.
    return PrecisionWeightNorm(conv, eager_init=eager_init, dtype="float32", autocast=False)


def res_block(x_in, num_filters, expansion, *, mixed_precision=False, eager_init=False):
    """Append a residual block: widen, narrow to 80% of the width, and convolve back to it."""
    opts = {"mixed_precision": mixed_precision, "eager_init": eager_init}
    x = conv2d_weightnorm(num_filters * expansion, 1, padding="same", activation="relu", **opts)(x_in)
    x = conv2d_weightnorm(int(num_filters * 0.8), 1, padding="same", **opts)(x)
    x = conv2d_weightnorm(num_filters, 3, padding="same", **opts)(x)
    return Add()([x_in, x])


def wdsr(scale, num_filters=32, num_res_blocks=8, res_block_expansion=6,
         nchan_in=1, nchan_out=None, per_band_skip=None, icnr=False, input_knees=1,
         learned_output_knee=None, learned_knee_bounds=(KNEE_MIN_E, KNEE_MAX_E),
         mixed_precision=False, eager_weight_norm_init=False):
    """Build the network.

    It maps ``(B, H, W, nchan_in)`` to ``(B, scale * H, scale * W, nchan_out)``: a trunk that mixes the bands,
    plus a skip branch of one convolution.

    Parameters
    ----------
    scale : int
        Output pixels per input pixel along each axis.
    num_filters, num_res_blocks, res_block_expansion : int
        Width of the trunk, its residual blocks, and how much wider a block is inside.
    nchan_in, nchan_out : int
        Channels of input and output. ``nchan_out`` defaults to ``nchan_in``.
    per_band_skip : bool, optional
        Skip branch with one convolution per output band, which reads that band alone, so that bands mix only
        in the trunk. Otherwise one convolution reads everything. Default: per band where the bands of input
        and output agree and there are several.
    icnr : bool
        Start the upsampling convolutions with :class:`~euclid_polish.training.models.common.ICNR`.
    input_knees : int
        Copies of every input band, each stretched at another knee: ``nchan_in = input_knees * nchan_out``,
        with band ``k`` at knee ``j`` in channel ``j * nchan_out + k``.
    learned_output_knee : float, optional
        Electrons. End in a learned output knee that starts here. Default: a stretched output.
    learned_knee_bounds : (float, float)
        Electrons. Bounds of that knee.
    mixed_precision : bool
        Compute the residual blocks, 95% of the arithmetic, in bfloat16. Everything else stays in float32,
        because bfloat16 has 8 significant bits: a stretched value of 10 would move in steps of 0.06. The
        variables are float32 either way, so the weights fit both builds.
    eager_weight_norm_init : bool
        See :class:`PrecisionWeightNorm`.

    Raises
    ------
    ValueError
        If the channels do not allow ``per_band_skip``.
    """
    nchan_out = nchan_in if nchan_out is None else nchan_out
    if per_band_skip is None:
        per_band_skip = nchan_in == nchan_out * input_knees and nchan_out > 1
    if per_band_skip and nchan_in != nchan_out * input_knees:
        raise ValueError(f"per_band_skip needs nchan_in == nchan_out * input_knees, got nchan_in={nchan_in}, "
                         f"nchan_out={nchan_out}, input_knees={input_knees}")

    def upsample(x, channels, name, kernel_size):
        """A convolution and a pixel shuffle to ``channels`` planes on the output grid."""
        # Every convolution has its own initializer, so their random starts are independent.
        x = conv2d_weightnorm(channels * scale ** 2, kernel_size, padding="same",
                              name=f"{name}_scale_{scale}",
                              kernel_initializer=ICNR(scale) if icnr else None,
                              eager_init=eager_weight_norm_init)(x)
        return Lambda(pixel_shuffle(scale))(x)

    x_in = Input(shape=(None, None, nchan_in))
    trunk = conv2d_weightnorm(num_filters, 3, padding="same", eager_init=eager_weight_norm_init)(x_in)
    for _ in range(num_res_blocks):
        trunk = res_block(trunk, num_filters, res_block_expansion, mixed_precision=mixed_precision,
                          eager_init=eager_weight_norm_init)
    main = upsample(trunk, nchan_out, "conv2d_main", 3)
    if per_band_skip:
        skips = []
        for k in range(nchan_out):
            band = Lambda(lambda t, k=k: t[..., k::nchan_out], name=f"skip_band_{k}_slice")(x_in)
            skips.append(upsample(band, 1, f"conv2d_skip_band_{k}", SKIP_KERNEL_SIZE))
        skip = Concatenate(axis=-1)(skips)
    else:
        skip = upsample(x_in, nchan_out, "conv2d_skip", SKIP_KERNEL_SIZE)

    x = Add()([main, skip])
    if learned_output_knee is not None:
        low, high = learned_knee_bounds
        x = LearnedOutputKnee(init_knee_e=learned_output_knee, min_e=low, max_e=high)(x)
    return Model(x_in, x, name="wdsr")
