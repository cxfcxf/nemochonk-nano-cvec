#!/usr/bin/env python3
"""Turn an abliterated Mistral 5 Nano (NemoChonk Nano 95B-A7B) into a control vector, by comparing it with the stock model.

    python3 extract.py --basalt PATH/TO/basalt STOCK.basalt EDITED.basalt OUT.gguf [--edit EDIT.gguf]

STOCK and EDITED are Basalt packs of the same format. --basalt is a Basalt source tree: its tools/ read the packs and write the GGUF.
--edit also writes the edit itself, as steps on the outputs of the matrices it changed. It is closer to the edited model.

Needs numpy, no GPU, and a few hundred MB of RAM. Nothing is trained and no weight is written.

How it works: abliteration changes a matrix W that writes to the residual stream into W' = W - Q K Q^T W, with a few directions Q
and their strengths K. So W' - W has the rank of Q, and an SVD gives Q back. K is a least-squares fit. The directions of a layer
are taken from the matrix stored in BF16 (the experts' latent up projection) where there is one, because MXFP8 rounding adds noise.
"""
import argparse
import json
import os
import pathlib
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np  # noqa: E402

# a pack's matrices that write to the residual stream -> their GGUF names
WRITERS = {"gdp_out": "attn_output", "attn_out": "attn_output", "shexp_down": "ffn_down_shexp", "moe_lat_up": "ffn_latent_up"}
CLEANEST = "moe_lat_up"


def decode(raw: bytes, tensor: dict) -> np.ndarray:
    """A BF16 or MXFP8 matrix as float32, [outputs, inputs]."""
    cols, rows = tensor["shape"]
    if tensor["type"] == "BF16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(rows, cols)
    if tensor["type"] != "MXFP8":
        raise SystemExit(f"type {tensor['type']} is not supported, expected BF16 or MXFP8")
    # 128 values: 4 power-of-two scales, one for 32 values, then the E4M3 codes
    blocks = np.frombuffer(raw, "u1").reshape(rows, cols // 128, 132)
    codes = blocks[:, :, 4:].reshape(rows, cols).astype(np.int32)
    scales = blocks[:, :, :4].reshape(rows, cols // 32).astype(np.int32)
    exp, man = (codes >> 3) & 15, codes & 7
    value = np.where(exp == 0, man / 8 * 2.0**-6, (1 + man / 8) * 2.0 ** (exp - 7.0))
    value = np.where(codes >> 7, -value, value)
    return (value * np.repeat(2.0 ** (scales - 127.0), 32, axis=1)).astype(np.float32)


def fit(stock: np.ndarray, edited: np.ndarray, rank: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Directions Q [n_embd, rank], strengths K [rank, rank], singular values, and the share of the change in Q that K misses."""
    diff = edited - stock
    probe = diff @ rng.standard_normal((diff.shape[1], 16), dtype=np.float32)
    basis, _ = np.linalg.qr(diff @ (diff.T @ probe))
    u, sizes, _ = np.linalg.svd(basis.T @ diff, full_matrices=False)
    q = (basis @ u)[:, :rank]
    change, before = q.T @ diff, q.T @ stock
    k = np.linalg.lstsq(before.T, -change.T, rcond=None)[0].T
    return q, k, sizes, float(np.linalg.norm(change + k @ before) / np.linalg.norm(change))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stock")
    ap.add_argument("edited")
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--basalt", required=True, help="a Basalt source tree")
    ap.add_argument("--edit", type=pathlib.Path, help="also write the edit itself here")
    ap.add_argument("--rank", type=int, default=3, help="directions a layer (default: 3, as in Heretic)")
    a = ap.parse_args()
    sys.path.insert(0, str(pathlib.Path(a.basalt) / "tools"))
    from gguf_writer import GGUFWriter
    from model_file import ModelFile

    packs = [ModelFile(a.stock), ModelFile(a.edited)]
    metas = [json.loads(p.read("meta")) for p in packs]
    tensors = metas[0]["tensors"]
    if metas[0]["arch"] != "mistral5" or metas[1]["tensors"] != tensors:
        raise SystemExit("these are not two Mistral 5 packs of the same format")
    files, starts = [open(p.path, "rb") for p in packs], [p.section("gguf")[0] for p in packs]

    def read(i: int, t: dict) -> bytes:
        files[i].seek(starts[i] + t["offset"])
        return files[i].read(t["bytes"])

    # a pack counts the mixers and the MLPs behind them, GGUF only the mixers
    mixers = [i for i, c in enumerate(metas[0]["gguf_kv"]["mistral5.layer_pattern"]) if c in "M*"]
    rng, layers = np.random.default_rng(0), {}
    for name, t in tensors.items():
        x, y = read(0, t), read(1, t)
        if x == y:
            continue
        block, kind = name.split(".")[1:3] if name.startswith("blk.") else ("", name)
        if kind not in WRITERS:
            raise SystemExit(f"{name} changed too: this script only knows the mixers' and the experts' output matrices")
        q, k, sizes, missed = fit(decode(x, t), decode(y, t), a.rank, rng)
        layer = mixers.index(int(block))
        layers.setdefault(layer, {})[kind] = (q.astype(np.float64), k.astype(np.float64))
        print(f"layer {layer:2d} {kind:10s} strengths {np.round(np.diag(k), 2)}  next size {sizes[a.rank] / sizes[0]:.3f}  missed {missed:.1%}")
    if not layers:
        raise SystemExit("the two packs hold the same weights")

    vector, edit = GGUFWriter(), GGUFWriter()
    vector.add("general.architecture", "controlvector")
    vector.add("controlvector.model_hint", "nemochonk")
    vector.add("controlvector.mode_hint", "project")
    vector.add("controlvector.layer_count", len(layers))
    edit.add("general.architecture", "nemochonk")
    edit.add("general.type", "adapter")
    edit.add("adapter.type", "lora")

    def put(w, name: str, m: np.ndarray) -> None:
        w.add_raw(name, list(m.shape[::-1]), "F32", np.ascontiguousarray(m, "<f4").tobytes())

    for layer, kinds in sorted(layers.items()):
        q, k = kinds[CLEANEST if CLEANEST in kinds else next(iter(kinds))]
        strengths, turn = np.linalg.eigh((k + k.T) / 2)
        q = np.linalg.qr(q @ turn)[0]
        for kind, (own_q, own_k) in kinds.items():
            r = q.T @ own_q
            put(edit, f"blk.{layer}.{WRITERS[kind]}.output.lora_a", q.T)
            put(edit, f"blk.{layer}.{WRITERS[kind]}.output.lora_b", -q @ (r @ own_k @ r.T))
        put(vector, f"direction.{layer}", (q * strengths).T)   # a direction's length is its strength
    vector.write(a.out)
    print(f"{a.out}: {a.rank} directions for each of {len(layers)} layers ({min(layers)} to {max(layers)})")
    if a.edit:
        edit.write(a.edit)
        print(f"{a.edit}: {sum(map(len, layers.values()))} outputs")


if __name__ == "__main__":
    main()
