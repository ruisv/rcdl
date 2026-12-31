#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export SAM 2.1 (hiera base+) as the two static, control-flow-free ONNX
graphs RCDL's promptable segmentation task runs on the NPU backends.

    python model_zoo/sam2/export_onnx.py \
        --encoder SAM21_DIR/sam2.1_hiera_base_plus.encoder.onnx \
        --decoder SAM21_DIR/sam2.1_hiera_base_plus.decoder.onnx \
        --out-dir model_zoo/sam2/onnx [--points 2] [--verify] [--sample IMAGE.jpg]

SAM21_DIR is a directory holding the X-AnyLabeling-flavoured SAM 2.1 exports
(vietanhdev's `sam2.1_hiera_base_plus_20260221`: an encoder and a decoder built
from Meta's checkpoint, Apache-2.0). RCDL knows SAM 2.1 through that pair, not
through Meta's `sam2` package — the pip package is only needed if you rebuild
those ONNX files from the checkpoint, which this script does not do.

The upstream pair cannot be compiled as-is. The encoder was exported with If
control flow and its nodes out of topological order; the compiler wants a flat,
ordered, static graph. The decoder's prompt tensors are dynamic in the batch /
label / point axes, and it carries mask-memory inputs which the default export
folds away. --keep-mask-memory preserves them for explicit feedback. So the
script walks each graph through:

  encoder  topologically sort every subgraph (the exporter emitted nodes out of
           order, If bodies included), inline each If's then-branch (the
           condition is constant at the fixed 1024x1024 input; measured equal
           to the untaken-branch run at cosine 0.9998), give every node a
           unique name, drop the dead condition subgraphs, freeze the three
           outputs to [1,32,256,256] / [1,64,128,128] / [1,256,64,64].
  decoder  freeze point_coords to [1,P,2] and point_labels to [1,P] (P = 2 by
           default; --points 6 pads the task's two slots). A box is two corners,
           a click is one point and -1-labelled pads — SAM 2's prompt encoder
           zeroes the embedding of a -1 label, same as SAM 1's. By default fold
           mask_input (zeros) and has_mask_input (0) into initializers so the
           decoder takes five inputs; --keep-mask-memory keeps both real.
           Freeze masks to [1,3,256,256] and iou_predictions to [1,3], rename,
           prune. --verify and --sample feed the selected P and memory width.

The encoder's input is the NORMALISED image — the upstream export does
(x/255 - ImageNet mean) / ImageNet std in Python. Nothing is folded here: the
compiler's --mean/--std takes exactly that division (mean 123.675, 116.28,
103.53 / std 58.395, 57.12, 57.375 in 0..255 units), so the task keeps feeding
raw 0..255 floats the way it does for the EdgeSAM builds.

--verify runs both graphs in onnxruntime and checks each rewrite against its
source (the encoder is a 264 MB graph at 1024x1024; budget a few minutes and
several GB of RAM). --sample adds the raw-input .npz files and the float
reference outputs the board check compares against.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ENCODER_OUTPUTS = {
    "high_res_feats_0": [1, 32, 256, 256],
    "high_res_feats_1": [1, 64, 128, 128],
    "image_embed": [1, 256, 64, 64],
}
DECODER_INPUTS = {
    "point_coords": (TensorProto.FLOAT, [1, None, 2]),
    "point_labels": (TensorProto.FLOAT, [1, None]),
}


# --------------------------------------------------------------------------- #
# graph surgery shared by both halves                                         #
# --------------------------------------------------------------------------- #
def topo_sort(graph: onnx.GraphProto, outer: set[str]) -> set[str]:
    """Order nodes when the exporter emitted them out of order, subgraphs
    included: their bodies read values the enclosing graph produces, so the
    enclosing graph's produced names seed each body's readiness set."""
    produced = set(outer)
    produced |= {value.name for value in graph.input}
    produced |= {init.name for init in graph.initializer}
    remaining = list(graph.node)
    ordered = []
    while remaining:
        ready = [n for n in remaining if all((not v) or v in produced for v in n.input)]
        if not ready:
            missing = sorted({v for n in remaining for v in n.input if v and v not in produced})
            raise SystemExit(f"cannot order graph; unresolved inputs: {missing[:5]}")
        for node in ready:
            ordered.append(node)
            produced.update(v for v in node.output if v)
        remaining = [n for n in remaining if n not in ready]
    del graph.node[:]
    graph.node.extend(ordered)
    return produced


def sort_subgraphs(graph: onnx.GraphProto, outer: set[str]) -> None:
    produced = topo_sort(graph, outer)
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                sort_subgraphs(attribute.g, produced)
            elif attribute.type == onnx.AttributeProto.GRAPHS:
                for child in attribute.graphs:
                    sort_subgraphs(child, produced)


def inline_if(model: onnx.ModelProto, choose: str) -> int:
    """Splice every If's chosen branch into the enclosing graph. The SAM 2.1
    encoder's conditions are constant at the fixed input shape, so one branch
    always runs; --verify checks the spliced graph against the original."""
    graph = model.graph
    new_nodes = []
    inlined = 0
    for node in graph.node:
        if node.op_type != "If":
            new_nodes.append(node)
            continue
        inlined += 1
        body = None
        for attribute in node.attribute:
            if (choose == "then" and attribute.name == "then_branch") or (
                choose == "else" and attribute.name == "else_branch"
            ):
                body = attribute.g
        if body is None:
            raise SystemExit(f"If node {node.name} has no {choose} branch")
        prefix = f"{node.name or 'if'}_{inlined}_"
        inner = {v.name for v in body.input}
        inner |= {init.name for init in body.initializer}
        inner |= {v for sub in body.node for v in sub.output}
        for init in body.initializer:
            clone = onnx.TensorProto()
            clone.CopyFrom(init)
            clone.name = prefix + init.name
            graph.initializer.append(clone)
        for sub in body.node:
            clone = onnx.NodeProto()
            clone.CopyFrom(sub)
            clone.name = prefix + (sub.name or sub.op_type)
            for i, v in enumerate(clone.input):
                if v in inner:
                    clone.input[i] = prefix + v
            for i, v in enumerate(clone.output):
                if v in inner:
                    clone.output[i] = prefix + v
            new_nodes.append(clone)
        # The branch's graph outputs ARE the If node's outputs: rename them.
        for out, target in zip(body.output, node.output):
            for produced_node in new_nodes:
                for i, v in enumerate(produced_node.output):
                    if v == prefix + out.name:
                        produced_node.output[i] = target
    del graph.node[:]
    graph.node.extend(new_nodes)
    return inlined


def rename_unique(model: onnx.ModelProto) -> int:
    """Every node gets a unique, non-empty name; zero-output nodes drop."""
    seen = set()
    kept = []
    for index, node in enumerate(model.graph.node):
        if not any(v for v in node.output):
            continue
        name = node.name or f"{node.op_type}_{index}"
        base, suffix = name, 1
        while name in seen:
            suffix += 1
            name = f"{base}_{suffix}"
        seen.add(name)
        clone = onnx.NodeProto()
        clone.CopyFrom(node)
        clone.name = name
        kept.append(clone)
    dropped = len(model.graph.node) - len(kept)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    return dropped


def prune_dead(model: onnx.ModelProto) -> int:
    """Drop nodes nothing consumes (an inlined If leaves its condition behind)."""
    removed = 0
    while True:
        consumed = {v for n in model.graph.node for v in n.input}
        outputs = {v.name for v in model.graph.output}
        keep = [
            n for n in model.graph.node
            if any(v and (v in consumed or v in outputs) for v in n.output)
        ]
        removed += len(model.graph.node) - len(keep)
        if len(keep) == len(model.graph.node):
            return removed
        del model.graph.node[:]
        model.graph.node.extend(keep)


def freeze_output(model: onnx.ModelProto, name: str, dims: list[int]) -> None:
    for value in model.graph.output:
        if value.name != name:
            continue
        tensor = value.type.tensor_type
        tensor.elem_type = TensorProto.FLOAT
        del tensor.shape.dim[:]
        for dim in dims:
            tensor.shape.dim.add().dim_value = dim
        return
    raise SystemExit(f"output not found: {name}")


def freeze_input(model: onnx.ModelProto, name: str, elem_type: int, dims: list[int]) -> None:
    for value in model.graph.input:
        if value.name != name:
            continue
        tensor = value.type.tensor_type
        tensor.elem_type = elem_type
        del tensor.shape.dim[:]
        for dim in dims:
            if dim is None:
                tensor.shape.dim.add()
            else:
                tensor.shape.dim.add().dim_value = dim
        return
    raise SystemExit(f"input not found: {name}")


def clean(model: onnx.ModelProto) -> onnx.ModelProto:
    """The shared tail: rename, prune, re-sort (inlining can break the order),
    and drop any subgraphs the prune left unreachable."""
    dropped = rename_unique(model)
    pruned = prune_dead(model)
    sort_subgraphs(model.graph, set())
    print(f"  renamed (dropped {dropped} zero-output), pruned {pruned} dead nodes")
    return model


# --------------------------------------------------------------------------- #
# encoder / decoder specific rewrites                                         #
# --------------------------------------------------------------------------- #
def export_encoder(source: Path, destination: Path, sim: bool = False) -> onnx.ModelProto:
    print("encoder:", source)
    model = onnx.load(str(source))
    sort_subgraphs(model.graph, set())
    for name, dims in ENCODER_OUTPUTS.items():
        freeze_output(model, name, dims)
    count = inline_if(model, "then")
    print(f"  sorted subgraphs, inlined {count} If node(s) (then branch)")
    clean(model)
    if sim:
        # The torch.onnx export drags ~4200 shape-computation nodes along
        # (Shape/Gather/Concat machinery for dynamic reshapes) and leaves
        # empty-string optional inputs on Resize/Pad. Simplifying folds all of
        # that into a static graph — 5207 -> 976 nodes here — which the rknn2
        # toolkit's fuse_ops pass requires (it crashes on the raw graph) and
        # which also compiles ~19% faster on the board: same NPU time, the
        # CPU-side shape plumbing is simply gone. Outputs verify identically.
        import onnxsim

        model, ok = onnxsim.simplify(model)
        if not ok:
            raise SystemExit("onnxsim failed on the cleaned encoder")
        strip_empty_optional_inputs(model)
        print(f"  simplified to {len(model.graph.node)} node(s)")
    onnx.checker.check_model(model)
    onnx.save(model, str(destination))
    size = destination.stat().st_size / 1024 / 1024
    print(f"  -> {destination} ({size:.1f} MB)")
    return model


def strip_empty_optional_inputs(model: onnx.ModelProto) -> None:
    """rknn-toolkit2's optimiser treats an empty-string optional input as a
    tensor that must exist. Strip trailing ones (they are omittable by
    truncation) and give the mid-list ones a real zero-size initializer."""
    g = model.graph
    for node in g.node:
        while node.input and node.input[-1] == "":
            del node.input[-1]
        for k, i in enumerate(node.input):
            if i == "":
                name = f"{node.name}_opt{k}"
                g.initializer.append(
                    numpy_helper.from_array(np.zeros(0, np.float32), name))
                node.input[k] = name


def export_decoder(source: Path, destination: Path, points: int,
                   keep_mask_memory: bool = False) -> onnx.ModelProto:
    print("decoder:", source)
    model = onnx.load(str(source))
    freeze_input(model, "point_coords", TensorProto.FLOAT, [1, points, 2])
    freeze_input(model, "point_labels", TensorProto.FLOAT, [1, points])
    for value in list(model.graph.input):
        for dim in value.type.tensor_type.shape.dim:
            if dim.HasField("dim_param") and dim.dim_param == "batch_size":
                dim.dim_value = 1
    if any(v.name == "orig_im_size" for v in model.graph.input):
        # The graph resizes mask logits to the original size itself; keep the
        # tensor but feed int32 and cast back for the Resize's int64 sizes.
        freeze_input(model, "orig_im_size", TensorProto.INT32, [2])
        consumers = [n for n in model.graph.node if "orig_im_size" in n.input]
        cast = helper.make_node("Cast", ["orig_im_size"], ["orig_im_size_cast"], to=TensorProto.INT64)
        model.graph.node.insert(0, cast)
        for node in consumers:
            for i, v in enumerate(node.input):
                if v == "orig_im_size":
                    node.input[i] = "orig_im_size_cast"

    # The task's default contract folds the memory input away (no previous
    # mask). --keep-mask-memory keeps them as real inputs instead, so a caller
    # can feed a previous prediction's low-res logits back for refinement —
    # the cosmoedge contract's fifth and sixth inputs, now real here too.
    if keep_mask_memory:
        freeze_input(model, "mask_input", TensorProto.FLOAT, [1, 1, 256, 256])
        freeze_input(model, "has_mask_input", TensorProto.FLOAT, [1])
    else:
        folded = []
        for value in list(model.graph.input):
            if value.name == "mask_input":
                folded.append(numpy_helper.from_array(np.zeros([1, 1, 256, 256], np.float32), "mask_input"))
            elif value.name == "has_mask_input":
                folded.append(numpy_helper.from_array(np.zeros([1], np.float32), "has_mask_input"))
        if folded:
            names = {init.name for init in folded}
            for value in list(model.graph.input):
                if value.name in names:
                    model.graph.input.remove(value)
            model.graph.initializer.extend(folded)
            print(f"  folded {len(folded)} mask-memory input(s) into constants")

    freeze_output(model, "masks", [1, 3, 256, 256])
    freeze_output(model, "iou_predictions", [1, 3])
    clean(model)
    onnx.checker.check_model(model)
    onnx.save(model, str(destination))
    size = destination.stat().st_size / 1024 / 1024
    print(f"  -> {destination} ({size:.1f} MB)")
    return model


# --------------------------------------------------------------------------- #
# verification and board-check samples                                        #
# --------------------------------------------------------------------------- #
def _session(path: Path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 1.0


def verify_encoder(original: Path, exported: Path) -> None:
    print("verify encoder (onnxruntime, a few minutes at 1024x1024)...")
    rng = np.random.default_rng(0)
    image = rng.normal(0.0, 1.0, (1, 3, 1024, 1024)).astype(np.float32)
    src, dst = _session(original), _session(exported)
    ref = src.run(None, {"image": image})
    got = dst.run(None, {"image": image})
    names = [o.name for o in dst.get_outputs()]
    bad = []
    for name, a, b in zip(names, ref, got):
        cosine = _cosine(a, b)
        print(f"  {name}: cosine {cosine:.6f}")
        if cosine < 0.9999:
            bad.append(f"{name} ({cosine:.6f})")
    if bad:
        raise SystemExit("encoder rewrite lost accuracy: " + ", ".join(bad))


def _decoder_feed(session, feats: dict[str, np.ndarray], coords: np.ndarray, labels: np.ndarray,
                  mem: np.ndarray | None = None, has_mem: float = 0.0) -> dict[str, np.ndarray]:
    """Feed a decoder by input name: the upstream and exported pairs differ in
    which mask-memory and original-size inputs they keep."""
    feed = {}
    for value in session.get_inputs():
        name = value.name
        if name in feats:
            tensor = feats[name]
        elif name == "point_coords":
            tensor = coords
        elif name == "point_labels":
            tensor = labels
        elif name == "mask_input":
            tensor = (np.zeros((1, 1, 256, 256), np.float32) if mem is None else mem)
        elif name == "has_mask_input":
            tensor = np.array([1.0 if has_mem else 0.0], np.float32)
        elif name == "orig_im_size":
            dtype = np.int32 if "int32" in value.type else np.int64 if "int64" in value.type else np.float32
            tensor = np.array([1024, 1024], dtype)
        else:
            raise SystemExit(f"verify_decoder: no sample value for decoder input {name!r}")
        feed[name] = np.ascontiguousarray(tensor)
    return feed


def verify_decoder(original: Path, exported: Path, embedding_files: dict[str, Path] | None,
                   points: int = 2) -> None:
    print("verify decoder (onnxruntime)...")
    rng = np.random.default_rng(1)
    feeds_static = {}
    if embedding_files:
        for name, path in embedding_files.items():
            feeds_static[name] = np.load(path)[name]
    else:
        feeds_static = {
            "image_embed": rng.normal(0, 1, (1, 256, 64, 64)).astype(np.float32),
            "high_res_feats_0": rng.normal(0, 1, (1, 32, 256, 256)).astype(np.float32),
            "high_res_feats_1": rng.normal(0, 1, (1, 64, 128, 128)).astype(np.float32),
        }
    coords = np.zeros((1, points, 2), np.float32)
    coords[0, 0] = (512.0, 480.0)
    labels = np.full((1, points), -1.0, np.float32)
    labels[0, 0] = 1.0

    src = _session(original)
    ref = src.run(None, _decoder_feed(src, feeds_static, coords, labels))

    dst = _session(exported)
    got_feeds = _decoder_feed(dst, feeds_static, coords, labels)
    got = dst.run(None, got_feeds)
    bad = []
    for name, a, b in zip([o.name for o in dst.get_outputs()], ref, got):
        cosine = _cosine(a, b)
        print(f"  {name}: cosine {cosine:.6f}")
        if cosine < 0.9999:
            bad.append(f"{name} ({cosine:.6f})")
    if bad:
        raise SystemExit("decoder rewrite lost accuracy: " + ", ".join(bad))
    if any(v.name == "mask_input" for v in dst.get_inputs()):
        # The refinement path has no folded twin to compare against; check the
        # graph runs with a mask fed back and that has=1 changes the answer.
        rng2 = np.random.default_rng(2)
        mem = rng2.normal(0, 4.0, (1, 1, 256, 256)).astype(np.float32)
        refined = dst.run(None, _decoder_feed(dst, feeds_static, coords, labels, mem, 1.0))
        same = all(_cosine(a, b) > 0.999999 for a, b in zip(got, refined))
        print(f"  has_mask_input=1 accepted; output changes: {not same}")
        if same:
            raise SystemExit("mask_input/has_mask_input did not change the decoder's answer")


def write_samples(out_dir: Path, image_path: Path, encoder: Path, decoder: Path,
                  points: int = 2) -> None:
    """The raw-input npz files and float reference outputs a board check runs on."""
    import cv2

    print("sample:", image_path)
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    canvas = np.full((1024, 1024, 3), 114, np.uint8)  # the task's pad value
    h, w = image.shape[:2]
    scale = min(1024 / w, 1024 / h)
    resized = cv2.resize(image, (round(w * scale), round(h * scale)))
    y, x = (1024 - resized.shape[0]) // 2, (1024 - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    raw = canvas.astype(np.float32).transpose(2, 0, 1)[None]  # [1,3,1024,1024] 0..255
    np.savez_compressed(out_dir / "sam21_encoder_input.npz", image=raw)

    normalised = (raw / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    enc = _session(encoder)
    feats = dict(zip([o.name for o in enc.get_outputs()], enc.run(None, {"image": normalised})))
    # The centre of the letterboxed image: the task's default prompt.
    coords = np.zeros((1, points, 2), np.float32)
    coords[0, 0] = (x + resized.shape[1] / 2, y + resized.shape[0] / 2)
    labels = np.full((1, points), -1.0, np.float32)
    labels[0, 0] = 1.0
    dec = _session(decoder)
    dec_feed = _decoder_feed(dec, feats, coords, labels)
    ref = dec.run(None, dec_feed)
    np.savez_compressed(
        out_dir / "sam21_decoder_input.npz",
        **dec_feed,
        **{f"ref_{i}": o for i, o in enumerate(ref)},
    )
    print("  wrote sam21_encoder_input.npz / sam21_decoder_input.npz (with ref_*)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--points", type=int, default=2, help="the decoder's prompt width (task default 2)")
    parser.add_argument("--keep-mask-memory", action="store_true",
                        help="keep mask_input/has_mask_input as real inputs instead of folding zeros")
    parser.add_argument("--sim", action="store_true",
                        help="statically simplify the encoder with onnxsim (rknn2 needs it; "
                             "also compiles ~19% faster on the board)")
    parser.add_argument("--verify", action="store_true", help="check each rewrite against its source in onnxruntime")
    parser.add_argument("--sample", type=Path, help="write board-check npz inputs and reference outputs for this image")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    enc_path = args.out_dir / "sam21_hiera_base_plus_encoder.onnx"
    dec_path = args.out_dir / "sam21_hiera_base_plus_decoder.onnx"
    if args.keep_mask_memory:
        dec_path = args.out_dir / "sam21_hiera_base_plus_decoder_mem.onnx"
    export_encoder(args.encoder, enc_path, args.sim)
    export_decoder(args.decoder, dec_path, args.points, args.keep_mask_memory)

    if args.verify:
        verify_encoder(args.encoder, enc_path)
        verify_decoder(args.decoder, dec_path, None, points=args.points)
    if args.sample:
        if not enc_path.exists():
            raise SystemExit("--sample needs the exported graphs")
        write_samples(args.out_dir, args.sample, enc_path, dec_path, points=args.points)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
