# SPDX-License-Identifier: Apache-2.0
"""The .rnpu container: "RNPU", a u32 version, then one tagged value
(little-endian) that src/npu/mpack.h reads:

    0 nil | 1 int (i64) | 2 float (f64) | 3 str (u32 n, utf-8)
    4 bytes (u64 n) | 5 list (u32 n, values) | 6 map (u32 n, str key + value)
"""
import struct

import numpy as np

MAGIC, VERSION = b"RNPU", 3


def _w(v, out):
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
            _w(x, out)
    elif isinstance(v, dict):
        out += b"\x06" + struct.pack("<I", len(v))
        for k, x in v.items():
            b = str(k).encode()
            out += struct.pack("<I", len(b)) + b
            _w(x, out)
    else:
        raise TypeError(f"cannot pack {type(v)}")


def dumps(v):
    out = bytearray(MAGIC + struct.pack("<I", VERSION))
    _w(v, out)
    return bytes(out)


def loads(b):
    """The value tree of an .rnpu file's bytes (bytes stay bytes)."""
    import struct as st
    if b[:4] != MAGIC:
        raise ValueError("not an .rnpu file")
    pos = 8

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
            return v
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
