"""Recreate the pinned private 093 QEM derivative; no scale or fidelity claims."""
import argparse
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import struct
import sys

RAW_SHA = '1de9b769bc28b8ca3bd85f16e81f065667d54f94c113f11f6e8af1c2fa53e3f4'
CONDITIONED_SHA = '0479840e8abe0d0b053f33407cffe3f43a0a0df6ed488927d78912780b4c75bb'
VERSIONS = {'numpy': '2.2.4', 'trimesh': '5.1.1', 'fast-simplification': '0.2.0'}


def _condition_bytes(raw, count):
    import numpy as np
    import trimesh
    versions = {'numpy': np.__version__, 'trimesh': trimesh.__version__,
                'fast-simplification': importlib.metadata.version('fast-simplification')}
    if versions != VERSIONS:
        raise ValueError('Conditioning dependency versions differ: '+repr(versions))
    mesh = trimesh.load_mesh(io.BytesIO(raw), file_type='stl', process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) != count or not np.isfinite(mesh.vertices).all():
        raise ValueError('Expected finite raw triangle mesh with the pinned face count')
    mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=8)
    if len(mesh.faces) != count or not np.isfinite(mesh.vertices).all():
        raise ValueError('Welding changed face count or produced nonfinite vertices')
    derivative = mesh.simplify_quadric_decimation(face_count=150000, aggression=7)
    if not 0 < len(derivative.faces) <= 150000 or not np.isfinite(derivative.vertices).all():
        raise ValueError('Invalid conditioned triangle count or vertices')
    # Preserve the official wrapper's default process=True and ordinary binary
    # STL exporter, including its header. No custom header or mesh repair.
    payload = derivative.export(file_type='stl')
    if (not isinstance(payload, bytes) or len(payload) < 84
            or struct.unpack_from('<I', payload, 80)[0] != len(derivative.faces)
            or len(payload) != 84+50*len(derivative.faces)):
        raise ValueError('Unexpected conditioned binary STL layout')
    return payload, versions


def condition(raw, output):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    receipt = output.with_suffix(output.suffix+'.json')
    if output.exists() or receipt.exists():
        raise FileExistsError('Conditioned output and receipt must be new')
    data = raw.read_bytes()
    if hashlib.sha256(data).hexdigest() != RAW_SHA:
        raise ValueError('Raw source SHA-256 does not match pinned 093 scan')
    if len(data) != 87847984 or struct.unpack_from('<I', data, 80)[0] != 1756958:
        raise ValueError('Unexpected pinned raw binary STL layout')
    payload, versions = _condition_bytes(data, 1756958)
    digest = hashlib.sha256(payload).hexdigest()
    matched = digest == CONDITIONED_SHA
    report = {'status': 'conditioned_hash_matched' if matched else 'conditioned_hash_mismatch',
        'private_only': True, 'native_units': 'unknown', 'physical_scale_verified': False,
        'tool_function_validated': False, 'geometry_fidelity_validated': False,
        'raw_sha256': RAW_SHA, 'conditioned_sha256': digest, 'expected_conditioned_sha256': CONDITIONED_SHA,
        'expected_hash_matched': matched, 'bytes': len(payload), 'faces': struct.unpack_from('<I', payload, 80)[0],
        'versions': versions, 'python': sys.version.split()[0],
        'algorithm': {'raw_process': False, 'merge_tex': True, 'merge_norm': True,
            'digits_vertex': 8, 'face_count': 150000, 'aggression': 7,
            'derivative_wrapper_process': True, 'export': 'Trimesh binary STL default header'}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as handle:
        handle.write(payload)
    with receipt.open('x', encoding='utf8') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    if not matched:
        raise ValueError('Conditioned SHA-256 differs; output and receipt retained')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Fresh private 150k STL path')
    args = parser.parse_args(argv)
    print(json.dumps(condition(args.raw, args.output), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
