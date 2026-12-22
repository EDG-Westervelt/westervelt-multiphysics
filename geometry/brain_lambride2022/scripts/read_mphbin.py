"""Reader for the COMSOL 5.6 binary mesh file mesh1.mphbin (format version 0.1, Mesh class version 7), written
from the byte layout found in this file; no COMSOL needed.

Layout (little-endian int32 i, float64 d; string = i n + n i chars; int[][] = i outer + per row (i len + data)):
  i 0, i 1 | tags | types | i 0 0 1 | string 'Mesh' | i version | i sdim | i 1 | 2 bytes | i nvertices | i lowest index
  coordinates: double[][] (sdim rows of length nvertices)
  i ntypes, then per element type:
    string name | int[][] elements (row r = r-th node of every element)
    i r, i c (parameter values): vtx (1, 0): none; edg: double[][]; tri: r*c records (d, d, i);
      volume types (nodes, 0): none
    i count, i len, len ints: geometric entity index of each element (domain / boundary / edge / vertex, 0-based)
    int[][] up/down (2 rows for triangles: the domains on the two sides, 0 = outside; empty otherwise)
  then per-boundary geometric data (not read).
Usage: python -I read_mphbin.py <mesh1.mphbin> <out.npz>"""
import struct, sys
import numpy as np


def read(path):
    b = open(path, 'rb').read()
    pos = 0

    def i32():
        nonlocal pos
        v = struct.unpack_from('<i', b, pos)[0]; pos += 4; return v

    def string():
        return ''.join(chr(i32()) for _ in range(i32()))

    def nested(dtype, size):
        nonlocal pos
        rows = []
        for _ in range(i32()):
            n = i32(); rows.append(np.frombuffer(b, dtype, n, pos).copy()); pos += size * n
        return rows

    assert (i32(), i32()) == (0, 1)
    [string() for _ in range(i32())]; [string() for _ in range(i32())]
    assert (i32(), i32(), i32()) == (0, 0, 1)
    assert string() == 'Mesh'
    version, sdim = i32(), i32()
    assert version == 7 and sdim == 3, (version, sdim)
    assert i32() == 1; pos += 2
    nv, low = i32(), i32()
    X = np.array(nested('<f8', 8)).T
    assert X.shape == (nv, 3) and low == 0
    types = {}
    for _ in range(i32()):
        name = string()
        el = np.array(nested('<i4', 4)).T                       # (n elements, nodes per element)
        r, c = i32(), i32()
        if name == 'edg':
            nested('<f8', 8)
        elif name == 'tri':
            pos += 20 * r * c
        else:
            assert c == 0, (name, r, c)
        cnt, ln = i32(), i32(); assert cnt == ln == len(el)
        ent = np.frombuffer(b, '<i4', ln, pos).copy(); pos += 4 * ln
        ud = nested('<i4', 4)
        types[name] = dict(elements=el, entity=ent, updown=np.array(ud).T if ud else None)
    # what follows (starting with 25 = number of boundaries) is per-boundary geometric data, not needed here
    rest = len(b) - pos
    return X, types, rest


if __name__ == '__main__':
    X, types, rest = read(sys.argv[1])
    print('bytes after the element sections (boundary geometry data, not read):', rest)
    print('vertices', len(X), 'bounding box', X.min(0).round(4), X.max(0).round(4))
    out = {'points': X}
    for name, t in types.items():
        el, ent = t['elements'], t['entity']
        assert el.min() >= 0 and el.max() < len(X)
        print(f'{name:5s} {len(el):6d} elements, entities {np.unique(ent).tolist() if len(np.unique(ent)) < 30 else len(np.unique(ent))}')
        out[name] = el; out[name + '_entity'] = ent
        if t['updown'] is not None:
            out[name + '_updown'] = t['updown']
    np.savez_compressed(sys.argv[2], **out)
