#!/usr/bin/env python3
"""Import an ONNX model to tensor-level MLIR (Linalg on tensors) with torch-mlir.

  import_onnx.py model.onnx --name NAME -o NAME.mlir [--opset N] [--fix-dims INPUT=D0,D1,...]... [--fold-constants]

Inputs need static shapes: --fix-dims gives that of an input whose dimensions
are symbolic in the file, or which has no shape there. A model below --opset
(default 20, a version torch-mlir's ONNX conversions cover) is upgraded to it;
one above it is imported as it is, with a warning. It is then imported into the
torch dialect, converted from ONNX to torch ops, and lowered through torch-mlir's
Linalg backend pipeline. The entry function is renamed @NAME, the name the rest
of the frontends/ tooling expects. Weights in files beside the model (external
data) are read from there.

--fold-constants computes, before the import, what depends only on constants or
on static shapes, with onnxscript's constant folding. Exporters often compute a
shape or an index table that way; where neither the shape inference nor
torch-mlir can follow, the import has dynamic shapes, or ops DHIR does not have.
"""
import argparse
import copy
import pathlib
import sys

DEFAULT_OPSET = 20

# What torch-mlir's own ONNX path runs between import and the Linalg backend.
TORCH_PIPELINE = ("builtin.module(func.func(convert-torch-onnx-to-torch),"
                  "torch-lower-to-backend-contract,func.func(cse,canonicalize))")
LINALG_PIPELINE = "builtin.module(torch-backend-to-linalg-on-tensors-backend-pipeline)"


def warn(text):
    print(f"import_onnx.py: warning: {text}", file=sys.stderr)


def graph_inputs(model_proto):
    """The inputs of an onnx.ModelProto that its caller must give. Files up to IR version 3 must list the initializers
    as inputs too, and some newer ones do."""
    initializers = {i.name for i in model_proto.graph.initializer}
    return [v for v in model_proto.graph.input if v.name not in initializers]


def static_shape(value_info):
    """The dimensions of a graph input, output or other value: an integer each, or None for a symbolic one. None instead
    of a list if the model does not say what shape it has."""
    tensor = value_info.type.tensor_type
    if not tensor.HasField("shape"):
        return None
    return [d.dim_value if d.HasField("dim_value") else None for d in tensor.shape.dim]


def shape_text(shape):
    return "no shape" if shape is None else f"the shape [{', '.join('?' if d is None else str(d) for d in shape)}]"


def graphs(graph):
    """A GraphProto and those inside its operators, such as the branches of an If."""
    yield graph
    for node in graph.node:
        for a in node.attribute:
            for g in ([a.g] if a.HasField("g") else []) + list(a.graphs):
                yield from graphs(g)


def standard(node):
    """Whether an operator is one of ONNX's own, which the shape inference knows."""
    return node.domain in ("", "ai.onnx")


def fix_dims(model_proto, dims):
    """A copy of an onnx.ModelProto whose inputs have the shapes in dims, {input name: list of integers}. ValueError if
    there is no such input, or if a shape contradicts a dimension that is static in the model. Warns of the other shapes
    in the file that are kept although an input's has changed."""
    fixed = copy.deepcopy(model_proto)
    inputs = {v.name: v for v in graph_inputs(fixed)}
    changed = False
    for name, shape in dims.items():
        if name not in inputs:
            raise ValueError(f"the model has no input {name!r}; its inputs: {', '.join(inputs)}")
        old = static_shape(inputs[name])
        if old is not None and (len(old) != len(shape) or any(o not in (None, n) for o, n in zip(old, shape))):
            raise ValueError(f"input {name!r} has {shape_text(old)}, which cannot become {list(shape)}")
        if old != list(shape):
            changed = True
            new = inputs[name].type.tensor_type.shape
            new.SetInParent()  # a scalar has a shape without dimensions
            del new.dim[:]
            for n in shape:
                new.dim.add().dim_value = n
    if changed:
        # The shapes that the file has for the values inside and for the outputs may be those of another batch, and the
        # shape inference would keep them. It finds them again, except the results of operators of other domains, which
        # it does not know: these keep what the file says.
        unchecked = []
        for graph in graphs(fixed.graph):
            inferred = {o for n in graph.node if standard(n) for o in n.output}
            others = {o: n.op_type for n in graph.node if not standard(n) for o in n.output}
            unchecked += [(v.name, others[v.name]) for v in [*graph.value_info, *graph.output]
                          if v.name in others and None not in (static_shape(v) or [None])]
            kept = [v for v in graph.value_info if v.name not in inferred]
            del graph.value_info[:]
            graph.value_info.extend(kept)
            for v in graph.output:
                if v.name in inferred:
                    for d in v.type.tensor_type.shape.dim:
                        d.Clear()
        if unchecked:
            value, op_type = unchecked[0]
            warn(f"{len(unchecked)} value(s) keep the shapes that the file gives, the first {value}, from {op_type}: "
                 "the shape inference does not know the operator, so they may not go with the new input shapes")
    return fixed


# What fold() leaves without a warning although the inputs are constants: these say how a constant is quantized.
QUANTIZATION = ("QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear")


def fold(model_proto):
    """A copy of an onnx.ModelProto in which the values that depend only on constants, or on static shapes, are
    computed. onnxscript's limits apply: it leaves an operator with over 8192 elements in an input, except a Transpose
    that is the input's only user, or over 512 x 512 in its result, unless that replaces inputs as large; and
    quantization, control flow (except an If with a constant condition, which becomes the branch taken), random
    numbers and most operators with several outputs. Warns of the operators left although all their inputs are
    constants, except quantization and those with a graph inside."""
    from onnxscript import ir, optimizer

    inputs = graph_inputs(model_proto)
    if len(inputs) != len(model_proto.graph.input):
        # onnxscript does not fold an initializer that is also listed as an input: a caller may give another value.
        model_proto = copy.deepcopy(model_proto)
        del model_proto.graph.input[:]
        model_proto.graph.input.extend(inputs)
        model_proto.ir_version = max(model_proto.ir_version, 4)  # files up to 3 must list them
    model = ir.serde.deserialize_model(model_proto)
    # By default ConstantOfShape is not folded, nor what depends on it: shapes often do.
    optimizer.fold_constants(model, onnx_shape_inference=True,
                             should_fold=lambda node: True if node.op_type == "ConstantOfShape" else None)
    optimizer.remove_unused_nodes(model)
    # An operator with a graph inside, such as a Loop, may use other values there.
    left = {n.op_type for n in model.graph.all_nodes()
            if n.op_type not in QUANTIZATION and n.inputs and
            all(x is None or x.const_value is not None for x in n.inputs) and
            not any(a.type in (ir.AttributeType.GRAPH, ir.AttributeType.GRAPHS) for a in n.attributes.values())}
    if left:
        warn(f"--fold-constants left operators whose inputs are all constants: {', '.join(sorted(left))}; they are too "
             "large, of a kind onnxscript does not fold, or could not be computed")
    return ir.serde.serialize_model(model)


def not_static(model_proto):
    """Two lists of (value, operator): the operators' results that a model gives neither a tensor type with a shape nor
    another type (torch-mlir takes such a value for a scalar, or stops at the operator), and those with a dimension it
    does not know."""
    unknown, dynamic = [], []
    for graph in graphs(model_proto.graph):
        types = {v.name: v for v in [*graph.output, *graph.value_info]}
        for node in graph.node:
            for o in filter(None, node.output):
                v = types.get(o)
                shape = static_shape(v) if v else None
                if shape is None and (v is None or v.type.WhichOneof("value") in (None, "tensor_type")):
                    unknown.append((o, node.op_type))
                elif shape and None in shape:
                    dynamic.append((o, node.op_type))
    return unknown, dynamic


def prepare(model_proto, opset=DEFAULT_OPSET, dims=None, fold_constants=False):
    """The onnx.ModelProto that torch-mlir imports: the model's own functions inlined, input shapes fixed, upgraded to
    opset, constants folded, shapes inferred. Warns of inputs whose shape is not static, of shapes that contradict each
    other, and of values whose shape could not be inferred, or, if the inputs are static, not all of it."""
    import onnx
    import onnx.inliner

    if model_proto.functions:  # neither the upgrade nor torch-mlir's importer takes them over
        model_proto = onnx.inliner.inline_local_functions(model_proto, convert_version=True)
    if dims:
        model_proto = fix_dims(model_proto, dims)
    static = True
    for v in graph_inputs(model_proto):
        shape = static_shape(v)
        if v.type.HasField("tensor_type") and (shape is None or None in shape):
            warn(f"input {v.name} has {shape_text(shape)}: --fix-dims {v.name}=D0,D1,... gives it one")
            static = False
    current = next((o.version for o in model_proto.opset_import if o.domain in ("", "ai.onnx")),
                   None)
    if current is not None and current < opset:
        model_proto = onnx.version_converter.convert_version(model_proto, opset)
    elif current is not None and current > opset:
        warn(f"the model uses opset {current}, above {opset}; importing it at {current}")
    if fold_constants:
        model_proto = fold(model_proto)
    try:
        onnx.shape_inference.infer_shapes(model_proto, strict_mode=True, data_prop=True)
        contradiction = False
    except onnx.shape_inference.InferenceError as e:
        contradiction = True
        warn(f"the shapes do not go together: {' '.join(str(e).split())}")
    model_proto = onnx.shape_inference.infer_shapes(model_proto, data_prop=True)  # leaves out what it fails on
    unknown, dynamic = not_static(model_proto)
    if unknown:
        value, op_type = unknown[0]
        warn(f"no shape could be inferred for {len(unknown)} value(s), the first {value}, from {op_type}")
    if dynamic and static and not contradiction:
        value, op_type = dynamic[0]
        hint = "" if fold_constants else "; --fold-constants may compute them"
        warn(f"{len(dynamic)} value(s) have dimensions that are only known at run time, the first {value}, from "
             f"{op_type}{hint}")
    return model_proto


def import_onnx(model_proto, name, opset=DEFAULT_OPSET, dims=None, fold_constants=False):
    """Returns the module's text for an onnx.ModelProto. dims is that of fix_dims."""
    from torch_mlir.compiler_utils import run_pipeline_with_repro_report
    from torch_mlir.dialects import torch as torch_d
    from torch_mlir.extras import onnx_importer
    from torch_mlir.ir import Context, StringAttr

    model_proto = prepare(model_proto, opset, dims, fold_constants)
    with Context() as context:
        torch_d.register_dialect(context)
        info = onnx_importer.ModelInfo(model_proto)
        module = info.create_module(context=context)
        onnx_importer.NodeImporter.define_function(info.main_graph, module.operation).import_all()
        run_pipeline_with_repro_report(module, TORCH_PIPELINE, "ONNX to torch backend contract")
        run_pipeline_with_repro_report(module, LINALG_PIPELINE, "torch backend to Linalg")

        funcs = [op for op in module.body.operations if op.operation.name == "func.func"]
        if len(funcs) != 1:
            raise ValueError(f"expected one function after import, found {len(funcs)}")
        funcs[0].attributes["sym_name"] = StringAttr.get(name)
        return module.operation.get_asm()


def input_dims(text):
    """The argparse type of --fix-dims: ("x", [6, 3, 224, 224]) for "x=6,3,224,224"."""
    name, _, shape = text.rpartition("=")
    dims = shape.split(",")
    if not name or not all(d.isdecimal() and int(d) > 0 for d in dims):
        raise argparse.ArgumentTypeError(f"{text!r} is not INPUT=D0,D1,... with positive integers")
    return name, [int(d) for d in dims]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", type=pathlib.Path)
    ap.add_argument("--name", required=True, help="name of the entry function")
    ap.add_argument("-o", "--output", required=True, type=pathlib.Path)
    ap.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    ap.add_argument("--fix-dims", type=input_dims, action="append", default=[], metavar="INPUT=D0,D1,...",
                    help="the shape of an input with symbolic dimensions or none; once for each such input")
    ap.add_argument("--fold-constants", action="store_true",
                    help="compute what depends only on constants before the import")
    args = ap.parse_args()
    dims = dict(args.fix_dims)
    if len(dims) != len(args.fix_dims):
        ap.error("--fix-dims gives the shape of one input more than once")

    import onnx

    try:
        text = import_onnx(onnx.load(args.onnx), args.name, args.opset, dims, args.fold_constants)
    except Exception as e:  # a failed torch-mlir pipeline puts its repro report in the message
        sys.exit(f"import_onnx.py: error: {type(e).__name__}: {e}")
    args.output.write_text(text)


if __name__ == "__main__":
    main()
