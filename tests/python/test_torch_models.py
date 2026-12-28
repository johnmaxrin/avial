"""The helpers that the builders of frontends/torch/models.py share, and export_program of frontends/torch/exporting.py,
on small modules: neither transformers nor timm is needed."""
import pathlib
import sys
import unittest
import unittest.mock

import torch
import torch.nn as nn
from torch_mlir import fx

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "frontends" / "torch"), str(REPO / "frontends" / "common")]
import exporting  # noqa: E402
import models  # noqa: E402


class Lookup(nn.Module):
    """A learned table indexed by a buffer, as the relative position bias of Swin."""

    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.randn(5, 3))
        self.register_buffer("index", torch.tensor([4, 0, 2, 2]))

    def forward(self, x):
        return x + self.table[self.index] + self.table[self.index].flip(0)


class ExportProgram(unittest.TestCase):
    def test_a_table_indexed_by_a_buffer_imports(self):
        model, x = Lookup().eval(), torch.randn(4, 3)
        with self.assertRaisesRegex(Exception, "Heterogeneous lists are not supported"):
            fx.export_and_import(model, x, output_type="torch")
        program = exporting.export_program(model, (x,))
        torch.testing.assert_close(program.module()(x), model(x))
        module = fx.export_and_import(program, output_type="linalg-on-tensors", decomposition_table={})
        self.assertIn("linalg.generic", module.operation.get_asm(large_elements_limit=4))

    def test_nothing_to_copy(self):
        program = exporting.export_program(nn.Linear(3, 2).eval(), (torch.randn(4, 3),))
        self.assertNotIn("clone", " ".join(str(n.target) for n in program.graph.nodes))


class PersistBuffers(unittest.TestCase):
    def test_every_buffer_is_in_the_state_dict(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Module())
        model[1].register_buffer("positions", torch.arange(3), persistent=False)
        self.assertNotIn("1.positions", model.state_dict())
        self.assertIs(models.persist_buffers(model), model)
        self.assertEqual(model.state_dict()["1.positions"].tolist(), [0, 1, 2])


class SettleBatchNorm(unittest.TestCase):
    def test_every_kind_of_batchnorm(self):
        for norm, shape in ((nn.BatchNorm1d, (8, 3)), (nn.BatchNorm2d, (4, 3, 5, 5)),
                            (nn.BatchNorm3d, (4, 3, 2, 5, 5))):
            with self.subTest(norm=norm.__name__):
                layer = norm(3, momentum=0.3)
                models.settle_batchnorm(nn.Sequential(layer), *shape)
                self.assertTrue(layer.running_mean.ne(0).all() and layer.running_var.ne(1).all())
                self.assertEqual((layer.momentum, layer.num_batches_tracked.item()), (0.3, 2))


class Fill(unittest.TestCase):
    def model(self):
        model = nn.Module()
        for name in ("a", "b"):
            model.register_module(name, nn.LayerNorm(2))
        return model

    def test_only_the_named_parameters(self):
        model = models.fill(self.model(), 7.0, "a.weight", "b.bias")
        self.assertEqual({n: p.tolist() for n, p in model.named_parameters()},
                         {"a.weight": [7, 7], "a.bias": [0, 0], "b.weight": [1, 1], "b.bias": [7, 7]})

    def test_a_suffix_without_a_parameter_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no parameter's name ends in c.weight"):
            models.fill(self.model(), 7.0, "a.weight", "c.weight")


class Redraw(unittest.TestCase):
    def test_only_the_named_parameters(self):
        model = nn.Sequential(nn.LayerNorm(50), nn.LayerNorm(50))
        models.redraw(model, 0.02, "1.bias")
        self.assertTrue(0.01 < model[1].bias.std() < 0.03)
        self.assertEqual((model[0].bias.any().item(), model[1].weight.eq(1).all().item()), (False, True))
        with self.assertRaisesRegex(ValueError, "no parameter's name ends in 2.bias"):
            models.redraw(model, 0.02, "2.bias")


class Named(nn.Module):
    """As a model of transformers: a misspelled keyword is ignored."""

    def forward(self, ids=None, mask=None, **kwargs):
        return {"out": ids if mask is None else ids * mask, "other": ids}


class ByName(unittest.TestCase):
    def test_inputs_and_fields(self):
        model, inputs = models.by_name(Named(), ("out",), ids=torch.tensor([3, 4]), mask=torch.tensor([1, 0]))
        self.assertEqual([y.tolist() for y in model(*inputs)], [[3, 0]])

    def test_an_unknown_input_is_an_error(self):
        with self.assertRaisesRegex(TypeError, "Named.forward has no masks"):
            models.by_name(Named(), ("out",), ids=torch.ones(2), masks=torch.ones(2))

    def test_a_missing_or_extra_input_is_an_error(self):
        model = models.ModelFields(Named(), ("ids", "mask"), ("out",))
        for inputs in ([torch.ones(2)], [torch.ones(2)] * 3):
            with self.subTest(inputs=len(inputs)), self.assertRaises(ValueError):
                model(*inputs)


class DeclaredChecks(unittest.TestCase):
    def declared(self, builder):
        with unittest.mock.patch.dict(models.MODELS, {"m": builder}):
            return models.declared_checks("m", *models.run("m"))

    def test_an_index_needs_a_margin(self):
        with self.assertRaisesRegex(ValueError, "m: output 1 is torch.int64 and has no margin"):
            self.declared(lambda: models.argmax_head())  # a lambda does not carry the builder's checks
        self.assertEqual(self.declared(models.argmax_head)["margins"][1]["margin"], 1e-3)

    def test_floats_and_bools_do_not(self):
        self.assertEqual(self.declared(lambda: (models.Lambda(lambda x: (x, x > 0)), (torch.randn(2, 3),))),
                         {"margins": {}})

    def test_an_unknown_check_is_an_error(self):
        with self.assertRaisesRegex(TypeError, "has no rtoll"):
            models.checks(rtoll=1e-3)


class Config(unittest.TestCase):
    """models.config on stand-ins for configuration classes of transformers."""

    class Plain:
        def __init__(self, attn_implementation=None, width=1, **ignored):
            self.fields = {"attn_implementation": attn_implementation, "width": width}

        def to_dict(self):
            return {"width": self.fields["width"]}

    class Cached(Plain):
        def __init__(self, use_cache=True, **fields):
            super().__init__(**fields)
            self.fields["use_cache"] = use_cache

        def to_dict(self):
            return {**super().to_dict(), "use_cache": self.fields["use_cache"]}

    def test_fields(self):
        self.assertEqual(models.config(self.Plain, width=3).fields, {"attn_implementation": "eager", "width": 3})
        self.assertEqual(models.config(self.Cached, "sdpa").fields,
                         {"attn_implementation": "sdpa", "width": 1, "use_cache": False})

    def test_a_misspelled_field_is_an_error(self):
        with self.assertRaisesRegex(TypeError, "Plain has no widht"):
            models.config(self.Plain, widht=3)


if __name__ == "__main__":
    unittest.main()
