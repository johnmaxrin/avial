"""The helpers of frontends/jax/models.py that choose weights and inputs, with numpy in the place of jax.numpy."""
import importlib.util
import pathlib
import sys
import types
import unittest
from unittest import mock

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
jax = types.ModuleType("jax")
jax.numpy = np
spec = importlib.util.spec_from_file_location("jax_models", REPO / "frontends" / "jax" / "models.py")
models = importlib.util.module_from_spec(spec)
with mock.patch.dict(sys.modules, {"jax": jax, "jax.numpy": np}):
    spec.loader.exec_module(models)


class Vary(unittest.TestCase):
    def test_biases_and_scales(self):
        """An addition of 0 or a multiplication by 1 can be left out without a trace, and any element of a constant
        weight read for another."""
        lstm = np.repeat([0, 1, 0, 0], 16).astype(np.float32)  # not constant, but most of its elements are alike
        weights = [np.zeros(64, np.float32), np.ones(64, np.float32), np.full((1, 1, 64), 1e-6, np.float32), lstm]
        for before, after in zip(weights, models.vary(0, weights)):
            self.assertEqual((after.shape, after.dtype), (before.shape, before.dtype))
            self.assertAlmostEqual((after - before).std(), 0.1, delta=0.03)
            self.assertEqual(len(np.unique(after)), 64)

    def test_spread(self):
        """Weights with little variation, among them embeddings that are all near 1, get more of it, around 0."""
        noise = models.images(0, 32, 16)
        for before in (0.02 * noise, 1 + 0.04 * noise):
            [same] = models.vary(0, [before])
            np.testing.assert_array_equal(same, before)
            [after] = models.vary(0, [before], spread=5.0)
            self.assertAlmostEqual(after.std(), 5 * before.std(), places=5)
            self.assertAlmostEqual(after.mean(), 0, places=5)
            self.assertEqual(after.dtype, np.float32)

    def test_left_alone(self):
        kernel, key = models.images(0, 3, 4), np.arange(2, dtype=np.uint32)  # the second as the state of a generator
        after = models.vary(0, [kernel, key], spread=5.0)
        np.testing.assert_array_equal(after[0], kernel)
        self.assertIs(after[1], key)


class Variable:
    """As a weight of a Keras layer."""
    def __init__(self, value):
        self.value = value

    def assign(self, value):
        self.value = value


class Builders(unittest.TestCase):
    """The weights of the models go through vary, whatever library the models come from."""
    initial = [np.zeros(64, np.float32), 0.02 * models.images(0, 32, 16)]  # a bias, and one of KerasHub's weights

    def check(self, weights, spread):
        expected = models.vary(7, self.initial, spread)
        self.assertEqual(len(weights), len(expected))
        for w, e in zip(weights, expected):
            np.testing.assert_array_equal(w, e)

    def test_keras(self):
        model = types.SimpleNamespace(trainable_variables=[Variable(w) for w in self.initial])
        self.assertIs(models.vary_weights(model, 7), model)
        self.check([v.value for v in model.trainable_variables], None)

    def test_kerashub(self):
        def backbone(width):
            return types.SimpleNamespace(trainable_variables=[Variable(w) for w in self.initial],
                                         non_trainable_variables=[Variable(np.arange(width))])

        keras = types.SimpleNamespace(utils=types.SimpleNamespace(set_random_seed=lambda seed: None))
        hub = types.SimpleNamespace(models=types.SimpleNamespace(Backbone=backbone))
        with mock.patch.dict(sys.modules, {"keras": keras, "keras_hub": hub}):
            _, (weights, others), inputs = models.kerashub_backbone(7, "Backbone", ("x",), width=3)
        self.check(weights, 5.0)
        self.assertEqual((others[0].tolist(), inputs), ([0, 1, 2], ("x",)))

    def test_nnx(self):
        nnx = types.SimpleNamespace(split=lambda model: ("graph", tuple(model)), merge=None)
        tree = types.SimpleNamespace(flatten=lambda t: (list(t), None), unflatten=lambda _, leaves: tuple(leaves))
        with mock.patch.dict(sys.modules, {"flax": types.SimpleNamespace(nnx=nnx)}), \
                mock.patch.object(models.jax, "tree", tree, create=True):
            _, params, _ = models.nnx_model(7, self.initial)
        self.check(params, None)


class Tokens(unittest.TestCase):
    def test_all_rows_but_the_first_have_padding(self):
        mask, ids = models.tokens(0, 6, 32)
        np.testing.assert_array_equal(mask, ids != 0)
        lengths = mask.sum(axis=1)
        self.assertEqual(lengths[0], 32)
        self.assertTrue(((16 <= lengths[1:]) & (lengths[1:] < 32)).all())

    def test_segments(self):
        """Both segments occur in the first row, and padding has segment 0."""
        mask, _ = models.tokens(0, 6, 32)
        segments = models.segments(mask)
        self.assertEqual((segments.dtype, segments[0].sum()), (np.int32, 16))
        self.assertFalse((segments * (1 - mask)).any())


if __name__ == "__main__":
    unittest.main()
