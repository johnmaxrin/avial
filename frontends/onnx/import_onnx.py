#!/usr/bin/env python3
"""Import an ONNX model to tensor-level MLIR (Linalg on tensors) with torch-mlir.

  import_onnx.py model.onnx --name NAME -o NAME.mlir [--opset N]

A model below --opset (default 20, a version torch-mlir's ONNX conversions
cover) is upgraded to it; one above it is imported as it is, with a warning. It is
then imported into the torch dialect, converted from ONNX to
torch ops, and lowered through torch-mlir's Linalg backend pipeline. The entry
function is renamed @NAME, the name the rest of the frontends/ tooling expects.
Inputs need static shapes.
"""
import argparse
import pathlib
import sys

DEFAULT_OPSET = 20

# What torch-mlir's own ONNX path runs between import and the Linalg backend.
TORCH_PIPELINE = ("builtin.module(func.func(convert-torch-onnx-to-torch),"
                  "torch-lower-to-backend-contract,func.func(cse,canonicalize))")
LINALG_PIPELINE = "builtin.module(torch-backend-to-linalg-on-tensors-backend-pipeline)"


def import_onnx(model_proto, name, opset=DEFAULT_OPSET):
    """Returns the module's text for an onnx.ModelProto."""
    import onnx
    from torch_mlir.compiler_utils import run_pipeline_with_repro_report
    from torch_mlir.dialects import torch as torch_d
    from torch_mlir.extras import onnx_importer
    from torch_mlir.ir import Context, StringAttr

    current = next((o.version for o in model_proto.opset_import if o.domain in ("", "ai.onnx")),
                   None)
    if current is not None and current < opset:
        model_proto = onnx.version_converter.convert_version(model_proto, opset)
    elif current is not None and current > opset:
        print(f"import_onnx.py: warning: the model uses opset {current}, above {opset}; "
              f"importing it at {current}", file=sys.stderr)
    model_proto = onnx.shape_inference.infer_shapes(model_proto, data_prop=True)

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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", type=pathlib.Path)
    ap.add_argument("--name", required=True, help="name of the entry function")
    ap.add_argument("-o", "--output", required=True, type=pathlib.Path)
    ap.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    args = ap.parse_args()

    import onnx

    try:
        text = import_onnx(onnx.load(args.onnx), args.name, args.opset)
    except Exception as e:  # a failed torch-mlir pipeline puts its repro report in the message
        sys.exit(f"import_onnx.py: error: {type(e).__name__}: {e}")
    args.output.write_text(text)


if __name__ == "__main__":
    main()
