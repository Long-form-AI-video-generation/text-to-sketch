"""Run the released TensorFlow model or read its checkpoint in a TF-only environment.

Execute this file directly with the original environment's Python. The native
wrapper checks provenance; this worker only reads tensors and runs inference.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np


WIDTH = 200
VOCAB_SIZE = 1004


def export_logits(tf, args):
    source = args.original_root.resolve()
    if not (source / "models" / "sketchformer.py").is_file():
        raise FileNotFoundError("Original Sketchformer checkout not found at {}".format(source))
    sys.path.insert(0, str(source))
    # Import just the released transformer and its relative imports, without the
    # original model registry eagerly importing every unrelated model.
    package = ModuleType("original_sketchformer_models")
    package.__path__ = [str(source / "models")]
    sys.modules[package.__name__] = package
    from original_sketchformer_models.sketchformer import Transformer
    import builders

    hps = json.loads(args.original_config.read_text(encoding="utf-8"))
    if (hps.get("max_seq_len") != WIDTH or hps.get("token_type") != "dictionary"
            or hps.get("use_continuous_data") is not False or hps.get("do_reconstruction") is not True):
        raise ValueError("Expected the released 200-position dictionary model config")

    # The released builder always reaches its training setup, even when
    # invoked for inference. Skip those branches, not any inference layers.
    hps.update(is_training=False, optimizer="", lr_scheduler="")

    class InferenceTransformer(Transformer):
        def prepare_model_trainer(self):
            """Do not build a training step for the reference inference model."""

    model = InferenceTransformer.__new__(InferenceTransformer)
    tf.keras.Model.__init__(model)
    model.hps = hps
    model.dataset = SimpleNamespace(
        hps={"use_continuous_data": False},
        tokenizer=SimpleNamespace(VOCAB_SIZE=VOCAB_SIZE),
        n_classes=345,
    )
    model.vocab_size = VOCAB_SIZE
    model.seq_len = WIDTH
    model.losses_manager = builders.losses.LossManager()
    model.metrics_manager = builders.keras_metrics.MetricManager()
    model.build_model()
    with np.load(args.input, allow_pickle=False) as archive:
        tokens = archive["tokens"]
    if tokens.ndim != 2 or tokens.shape[1] != WIDTH or not len(tokens) or tokens.dtype.kind not in "iu":
        raise ValueError("Expected nonempty integer tokens shaped [N, 200]")
    data = tf.convert_to_tensor(tokens.astype(np.int64, copy=False), dtype=tf.int64)
    decoder_input = data[:, :-1]
    masks = builders.utils.create_masks(data, decoder_input)
    model.call(data, decoder_input, False, *masks)  # Materialize all inference weights.
    checkpoint = tf.train.Checkpoint(transformer=model)
    status = checkpoint.restore(str(args.checkpoint))
    status.assert_existing_objects_matched()
    status.expect_partial()  # Original checkpoint also contains training state.
    logits = model.call(data, decoder_input, False, *masks)["recon"].numpy()
    np.save(str(args.output), logits.astype(np.float32, copy=False), allow_pickle=False)


def export_checkpoint_tensors(tf, args):
    reader = tf.train.load_checkpoint(str(args.checkpoint))
    tensors = {
        key: reader.get_tensor(key)
        for key, dtype in reader.get_variable_to_dtype_map().items()
        if (dtype.is_floating or dtype.is_integer) and "OPTIMIZER_SLOT" not in key
        and not key.startswith("optimizer/")
    }
    np.savez(str(args.output), **tensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    logits = commands.add_parser("logits")
    logits.add_argument("--original-root", type=Path, required=True)
    logits.add_argument("--original-config", type=Path, required=True)
    logits.add_argument("--input", type=Path, required=True)
    tensors = commands.add_parser("checkpoint-tensors")
    for command in (logits, tensors):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command is None:
        parser.error("choose logits or checkpoint-tensors")
    if args.checkpoint.suffix == ".index":
        args.checkpoint = args.checkpoint.with_suffix("")

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf

    if args.command == "logits":
        export_logits(tf, args)
    else:
        export_checkpoint_tensors(tf, args)


if __name__ == "__main__":
    main()
