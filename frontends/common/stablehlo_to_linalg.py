"""The lowering of StableHLO to linalg on tensors, shared by the exporters that go through StableHLO (jax and
torch_stablehlo).

It runs in torch-mlir's Python package, which has the dialect and the passes; neither torch nor JAX is needed. Importing
this module takes the standard library only: an exporter imports it before it knows whether its export is current, and
needs torch-mlir only if it is not.
"""

# The lowering of torch-mlir's own StableHLO tests (stablehlo_backends/linalg_on_tensors.py in its torch_mlir_e2e_test),
# after three steps for what JAX writes: in a portable artifact, an op of CHLO (erf, top_k) is a stablehlo.composite
# that names a private function with its decomposition, and functions like jax.nn.relu are private functions too.
PIPELINE = ("builtin.module(func.func(stablehlo-legalize-composite-to-call),inline,symbol-dce,"
            "func.func(chlo-legalize-to-stablehlo,stablehlo-aggressive-simplification),stablehlo-legalize-to-linalg,"
            "stablehlo-convert-to-signless,canonicalize,cse)")
# Dialects that must be gone after PIPELINE. stablehlo-legalize-to-linalg is a partial conversion: it reports success
# with the ops left that it has no pattern for.
SOURCE_DIALECTS = ("stablehlo", "chlo", "vhlo", "sdy", "mhlo", "torch", "torch_c")
# How the names of the attributes begin that JAX and torch-mlir put on modules and functions (mhlo.num_partitions,
# jax.uses_shape_polymorphism, torch.debug_module_name, ...). They mean nothing to DHIR.
SOURCE_ATTRIBUTES = tuple(f"{dialect}." for dialect in (*SOURCE_DIALECTS, "jax"))


def leftovers(operation):
    """The names of the ops inside operation that belong to SOURCE_DIALECTS, each once, in order; not those inside of
    such an op."""
    found = {}
    for region in operation.regions:
        for block in region:
            for op in block:
                if op.operation.name.split(".")[0] in SOURCE_DIALECTS:
                    found[op.operation.name] = None
                else:
                    found.update(dict.fromkeys(leftovers(op.operation)))
    return list(found)


def import_stablehlo():
    """torch-mlir's StableHLO binding, with the passes of PIPELINE registered. It has no public name in the package, so
    the pinned version matters."""
    from torch_mlir.dialects import torch  # noqa: F401  registers stablehlo-aggressive-simplification
    from torch_mlir._mlir_libs import _stablehlo

    _stablehlo.register_stablehlo_passes()
    return _stablehlo


def run_passes(module, pipeline):
    """Runs a pass pipeline on a module, in place. Raises an MLIRError with the diagnostics if it fails."""
    from torch_mlir.passmanager import PassManager

    # torch_mlir.fx turns this on, which prints the diagnostics and leaves them out of the error.
    module.context.emit_error_diagnostics = False
    PassManager.parse(pipeline, context=module.context).run(module.operation)


def clean(module, name):
    """Renames the module's only function to name, and removes the attributes of SOURCE_ATTRIBUTES."""
    from torch_mlir.ir import ArrayAttr, DictAttr, StringAttr

    def without(attributes):
        return DictAttr.get({a.name: a.attr for a in attributes if not a.name.startswith(SOURCE_ATTRIBUTES)})

    functions = list(module.body)
    if len(functions) != 1:
        raise ValueError(f"{len(functions)} functions are left after inlining, expected 1")
    function = functions[0].operation
    with module.context:  # for the new attributes
        for operation in (module.operation, function):
            for attribute in [a for a in operation.attributes if a.startswith(SOURCE_ATTRIBUTES)]:
                del operation.attributes[attribute]
        for key in ("arg_attrs", "res_attrs"):
            if key in function.attributes:
                function.attributes[key] = ArrayAttr.get([without(d) for d in function.attributes[key]])
        function.attributes["sym_name"] = StringAttr.get(name)


def to_linalg(module, name):
    """Lowers a module of StableHLO to linalg on tensors, in place, with the one function @name. ValueError if ops of
    StableHLO are left."""
    import_stablehlo()
    run_passes(module, PIPELINE)
    if ops := leftovers(module.operation):
        raise ValueError(f"no lowering to linalg for {', '.join(ops)}")
    clean(module, name)
