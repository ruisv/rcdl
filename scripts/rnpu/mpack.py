# SPDX-License-Identifier: Apache-2.0
"""The .rnpu container: "RNPU", a u32 version, then one tagged value
(little-endian) that src/npu/mpack.h reads:

    0 nil | 1 int (i64) | 2 float (f64) | 3 str (u32 n, utf-8)
    4 bytes (u64 n) | 5 list (u32 n, values) | 6 map (u32 n, str key + value)
    7 the same bytes as an earlier 4 (u32: its index among the 4s of
      SHARED bytes or more, in file order) -- format 4 only

A model whose weights repeat (ALBERT runs one layer twelve times: Kokoro's
text side) stores each large blob once; one without repeats is written as
format 3, byte for byte what it was.

A runtime reads a file's names one by one, so it does not notice one it does
not know. Hence the rule for a new name (an attribute of a node, a tensor's or
the model's): if a runtime that ignores it would give other results, the files
that carry it are written as format 5, which older runtimes refuse with a
clear message, and the runtime reads 5 beside 3 and 4. If ignoring it only
costs speed, the format stays. Either way the name goes into KNOWN; the tests
compile with RNPU_STRICT=1, which stops at a name that is not there. (All of
KNOWN's belong to formats 3 and 4 so far: there is no format 5 yet.)
"""
import hashlib
import struct

import numpy as np

MAGIC, VERSION = b"RNPU", 3
KNOWN = set("""
a_q act act_alpha act_beta activations add add_min add_mul add_q align_corners alpha at axes axis b_q batch
batch_axis beta bf16 bias bits block blocksize bn_alu bn_cfg bn_mul bn_mul_operand bn_mul_pc bs_alu bs_cfg
bs_mul bs_ow_cfg c channels chips col_scale count_include_pad ctm cubic_a data data_format deconv deconv_h
depth depthwise dil dilations direction dtype dyn_b dyn_b_off dyn_off dyn_scale dyn_stride dyn_t dyn_w epsilon
equation ew_cfg exclude_outside exclusive feature_mode flatten fmod fmt fp16 gamma group groups h hi hidden in
in_c in_h in_q in_w inputs integer k kernel kh kind kw largest last layout left linear_before_reset lo
lut_step lut_table max mean min minmax mode mul name nearest negative nodes npu_raw off offset_pend on op out
out_c out_q out_scale out_shift outputs p packed_input padding pads pc_scale pc_zp perm pixels positive
post_add post_mul prelu prelu_in_absmax q rdma_mode reduce reduction relu reverse root row_scale rows scales
sh shape size starts std steps stride strides sw tanh tensor tensors time_axis to transA transB upper value w
w16 w_q w_scales w_zps weights where
""".split())  # what src/npu reads
FOR_READERS = {"compiler", "output_padding"}  # the runtime needs neither: the version; and the shapes are resolved
SHARED = 1 << 16  # (bytes values this long or longer are shared when they repeat)


def _w(v, out, seen=None):
    if seen is not None and isinstance(v, (bytes, bytearray, memoryview, np.ndarray)):
        b = np.ascontiguousarray(v).tobytes() if isinstance(v, np.ndarray) else bytes(v)
        if len(b) >= SHARED:
            h = hashlib.blake2b(b, digest_size=20).digest()
            if h in seen["index"]:
                out += b"\x07" + struct.pack("<I", seen["index"][h])
                seen["refs"] += 1
                return
            seen["index"][h] = len(seen["index"])
        out += b"\x04" + struct.pack("<Q", len(b)) + b
        return
    if v is None:
        out += b"\x00"
    elif isinstance(v, (bool, np.bool_)):
        out += b"\x01" + struct.pack("<q", int(v))
    elif isinstance(v, (int, np.integer)):
        out += b"\x01" + struct.pack("<q", int(v))
    elif isinstance(v, (float, np.floating)):
        out += b"\x02" + struct.pack("<d", float(v))
    elif isinstance(v, str):
        b = v.encode()
        out += b"\x03" + struct.pack("<I", len(b)) + b
    elif isinstance(v, (bytes, bytearray, memoryview)):
        out += b"\x04" + struct.pack("<Q", len(v)) + bytes(v)
    elif isinstance(v, np.ndarray):
        b = np.ascontiguousarray(v).tobytes()
        out += b"\x04" + struct.pack("<Q", len(b)) + b
    elif isinstance(v, (list, tuple)):
        out += b"\x05" + struct.pack("<I", len(v))
        for x in v:
            _w(x, out, seen)
    elif isinstance(v, dict):
        out += b"\x06" + struct.pack("<I", len(v))
        for k, x in v.items():
            b = str(k).encode()
            out += struct.pack("<I", len(b)) + b
            _w(x, out, seen)
    else:
        raise TypeError(f"cannot pack {type(v)}")


def unknown(model):
    """The names in a model's tree that no rule has been decided for (above)."""
    parts = [model] + [x for k in ("inputs", "tensors", "nodes") for x in model.get(k, []) if isinstance(x, dict)]
    return sorted({k for p in parts for k in p} - KNOWN - FOR_READERS)


def dumps(v):
    out = bytearray(MAGIC + struct.pack("<I", VERSION))
    seen = {"index": {}, "refs": 0}
    _w(v, out, seen)
    if seen["refs"]:
        out[4:8] = struct.pack("<I", 4)
    return bytes(out)


def loads(b):
    """The value tree of an .rnpu file's bytes (bytes stay bytes)."""
    import struct as st
    if b[:4] != MAGIC:
        raise ValueError("not an .rnpu file")
    pos = 8
    shared = []

    def r():
        nonlocal pos
        tag = b[pos]
        pos += 1
        if tag == 0:
            return None
        if tag == 1:
            v = st.unpack_from("<q", b, pos)[0]
            pos += 8
            return v
        if tag == 2:
            v = st.unpack_from("<d", b, pos)[0]
            pos += 8
            return v
        if tag == 3:
            n = st.unpack_from("<I", b, pos)[0]
            pos += 4
            v = b[pos:pos + n].decode()
            pos += n
            return v
        if tag == 4:
            n = st.unpack_from("<Q", b, pos)[0]
            pos += 8
            v = b[pos:pos + n]
            pos += n
            if n >= SHARED:
                shared.append(v)
            return v
        if tag == 7:
            k = st.unpack_from("<I", b, pos)[0]
            pos += 4
            return shared[k]
        if tag == 5:
            n = st.unpack_from("<I", b, pos)[0]
            pos += 4
            return [r() for _ in range(n)]
        if tag == 6:
            n = st.unpack_from("<I", b, pos)[0]
            pos += 4
            d = {}
            for _ in range(n):
                k = st.unpack_from("<I", b, pos)[0]
                pos += 4
                key = b[pos:pos + k].decode()
                pos += k
                d[key] = r()
            return d
        raise ValueError(f"bad tag {tag}")

    return r()
