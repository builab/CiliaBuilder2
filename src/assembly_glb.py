"""Write glTF 2.0 meshes once and reference them from world-positioned nodes."""

import json
import struct
import tempfile

import numpy as np


def _linear(rgb):
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def write_glb(path, drawings, matrix_blocks):
    nodes, meshes, materials, views, accessors = [], [], [], [], []
    roots = []
    total = 0
    with tempfile.TemporaryFile() as binary:
        def accessor(array, dtype, kind, component, *, bounds=False):
            a = np.ascontiguousarray(array, dtype=dtype)
            if not np.isfinite(a).all():
                raise ValueError("Invalid vertex data in assembly.")
            offset = binary.tell()
            binary.write(memoryview(a).cast("B"))
            binary.write(b"\0"*(-a.nbytes % 4))
            acc = dict(bufferView=len(views), componentType=component, count=len(a), type=kind)
            if bounds:
                acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
            views.append(dict(buffer=0, byteOffset=offset, byteLength=a.nbytes))
            accessors.append(acc)
            return len(accessors)-1

        for name, (v,n,t,vc), color, poses in drawings:
            attrs = dict(POSITION=accessor(v,"<f4","VEC3",5126,bounds=True),
                         NORMAL=accessor(n,"<f4","VEC3",5126))
            factor = np.asarray(color, float)/255
            factor[:3] = _linear(factor[:3])
            transparent = factor[3] < 1
            if vc is not None:
                rgba = vc.astype(float)/255
                rgba[:,:3] = _linear(rgba[:,:3])
                attrs["COLOR_0"] = accessor(rgba,"<f4","VEC4",5126)
                transparent = np.any(rgba[:,3] < 1)
                factor = np.ones(4)
            primitive = dict(attributes=attrs, indices=accessor(t.reshape(-1),"<u4","SCALAR",5125),
                             material=len(materials))
            materials.append(dict(pbrMetallicRoughness=dict(baseColorFactor=factor.tolist(), metallicFactor=0,
                                                           roughnessFactor=1), doubleSided=True,
                                  alphaMode="BLEND" if transparent else "OPAQUE"))
            mesh = len(meshes)
            meshes.append(dict(name=name, primitives=[primitive]))
            group = len(nodes)
            roots.append(group)
            nodes.append(dict(name=name, children=list(range(group+1,group+1+len(poses)))))
            for block in matrix_blocks(poses):
                nodes.extend(dict(mesh=mesh, matrix=matrix) for matrix in block.tolist())
            total += len(poses)
        if not total:
            raise ValueError("No displayed CiliaBuilder2 assembly geometry to export.")
        size = binary.tell()
        data = dict(asset=dict(version="2.0", generator="CiliaBuilder2"), scene=0, scenes=[dict(nodes=roots)],
                    nodes=nodes, meshes=meshes, materials=materials, buffers=[dict(byteLength=size)],
                    bufferViews=views, accessors=accessors)
        header = json.dumps(data, separators=(",",":"), allow_nan=False).encode()
        header += b" " * (-len(header)%4)
        length = 28+len(header)+size
        if length >= 2**32:
            raise ValueError("Assembly exceeds the GLB 4 GiB file limit.")
        import shutil
        with path.open("wb") as stream:
            stream.write(struct.pack("<4sIII4s", b"glTF", 2, length, len(header), b"JSON"))
            stream.write(header)
            stream.write(struct.pack("<I4s", size, b"BIN\0"))
            binary.seek(0)
            shutil.copyfileobj(binary, stream)
    return total
