"""What the exporters of the models of models.py share (those of the torch, onnx and tosa frontends): the packages an
export depends on, the reason in a failure, and, for torch and tosa, the exported program torch-mlir imports. Importing
this module takes the standard library only, since an exporter compares the packages' versions before it knows whether
it has to import torch."""
import re
import sys

# Packages other than torch and torchvision that models.py builds models with, and those models: a new version makes the
# exports of these models out of date, and no others. A builder that uses another package needs a key of its own here:
# check_packages only notices a missing model of the packages that have one (tests/python/test_export.py checks
# the keys).
MODEL_PACKAGES = {
    "transformers": ("bert_tiny", "gpt2_tiny", "llama_tiny", "llama_tiny_sdpa", "bart_tiny", "t5_tiny", "bloom_tiny",
                     "qwen3_tiny", "whisper_tiny_enc", "wav2vec2_tiny", "bert_base", "gpt2_small"),
    "timm": ("deit_tiny_distilled", "mobilevit_xxs", "levit_128s", "mixer_s16", "poolformer_s12", "ghostnet_100",
             "hrnet_w18_small", "dla34", "efficientvit_b0", "fastvit_t8", "edgenext_xx_small", "swin_tiny_timm"),
}


def packages(name, common):
    """The packages whose versions an export of the model depends on: common, those of every model, and its own."""
    return (*common, *(package for package, models in MODEL_PACKAGES.items() if name in models))


def check_packages(name):
    """Raises if a package of MODEL_PACKAGES is imported, now that the model is built, but the model is not listed for
    it: a new version of the package would not make its export out of date."""
    if unlisted := [p for p, models in MODEL_PACKAGES.items() if p in sys.modules and name not in models]:
        raise ValueError(f"{name} is built with {', '.join(unlisted)}: add it to MODEL_PACKAGES in "
                         "frontends/torch/exporting.py")


def first_error(text):
    """What went wrong, from the message of an exception: its first diagnostic, without the source location, or its
    first line if it has none. A failed pass of torch-mlir starts with a headline that names no op."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    line = next((line for line in lines if line.startswith("error:")), lines[0] if lines else "no message")
    return re.sub(r'^error: (callsite\(.*?\)+: |"[^"]*":\d+:\d+: |unknown: )?', "", line)


def export_program(model, inputs):
    """The model as an ExportedProgram with torch-mlir's decompositions, as fx.export_and_import makes it, in a form its
    importer accepts: the importer puts parameters and buffers into the graph as plain tensors and stops with
    "Heterogeneous lists are not supported" when one is an element of a list, as the buffer b is in table[b]. Such an
    element becomes a copy of the tensor, made in the graph."""
    import torch
    from torch_mlir.extras.fx_decomp_util import get_decomposition_table

    program = torch.export.export(model, inputs, strict=False).run_decompositions(get_decomposition_table())
    signature, graph = program.graph_signature, program.graph
    state = {*signature.inputs_to_parameters, *signature.inputs_to_buffers,
             *signature.inputs_to_lifted_tensor_constants}
    for node in list(graph.nodes):
        lists = [arg for arg in node.args if isinstance(arg, (list, tuple))]
        elements = [e for arg in lists for e in arg if isinstance(e, torch.fx.Node) and e.name in state]
        for element in dict.fromkeys(elements):
            with graph.inserting_before(node):
                copy = graph.call_function(torch.ops.aten.clone.default, (element,))
            copy.meta = dict(element.meta)
            node.replace_input_with(element, copy)
    return program
