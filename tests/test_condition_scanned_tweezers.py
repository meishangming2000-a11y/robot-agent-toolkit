import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools import condition_scanned_tweezers as conditioning


def test_unpinned_raw_is_rejected_without_importing_mesh_dependencies(tmp_path, monkeypatch):
    raw = tmp_path/'unrelated.stl'
    raw.write_bytes(b'not the pinned 093 source')
    output = tmp_path/'conditioned.stl'
    def forbidden(*args):
        raise AssertionError('mesh processing must not start')
    monkeypatch.setattr(conditioning, '_condition_bytes', forbidden)
    with pytest.raises(ValueError, match='Raw source SHA-256'):
        conditioning.condition(raw, output)
    assert not output.exists()
    assert not output.with_suffix('.stl.json').exists()
    assert raw.read_bytes() == b'not the pinned 093 source'


@pytest.mark.parametrize('existing', ['output', 'receipt', 'raw_alias'])
def test_no_overwrite_before_source_read(tmp_path, existing):
    raw = tmp_path/'raw.stl'
    raw.write_bytes(b'keep raw')
    output = raw if existing == 'raw_alias' else tmp_path/'conditioned.stl'
    protected = output.with_suffix('.stl.json') if existing == 'receipt' else output
    if protected != raw:
        protected.write_bytes(b'keep output')
    before = protected.read_bytes()
    with pytest.raises(FileExistsError):
        conditioning.condition(raw, output)
    assert protected.read_bytes() == before
    assert raw.read_bytes() == b'keep raw'


def fake_dependencies(monkeypatch, *, version='5.1.1', bad_vertices=False):
    calls = []
    exported = bytes(80)+struct.pack('<I', 1)+bytes(50)
    class Mesh:
        def __init__(self, count):
            self.faces = np.zeros((count, 3), dtype=np.int64)
            self.vertices = np.array([[float('nan') if bad_vertices else 0., 0., 0.]])
        def merge_vertices(self, **kwargs):
            calls.append(('merge', kwargs))
        def simplify_quadric_decimation(self, **kwargs):
            calls.append(('simplify', kwargs))
            return Mesh(1)
        def export(self, **kwargs):
            calls.append(('export', kwargs))
            return exported
    def load_mesh(stream, **kwargs):
        calls.append(('load', stream.read(), kwargs))
        return Mesh(2)
    monkeypatch.setitem(sys.modules, 'trimesh', SimpleNamespace(
        __version__=version, Trimesh=Mesh, load_mesh=load_mesh))
    monkeypatch.setattr(conditioning.importlib.metadata, 'version', lambda name: '0.2.0')
    return calls, exported


def test_conditioner_forwards_exact_original_flags_to_fake_dependencies(monkeypatch):
    calls, exported = fake_dependencies(monkeypatch)
    actual, versions = conditioning._condition_bytes(b'verified raw bytes', 2)
    assert actual == exported
    assert calls == [
        ('load', b'verified raw bytes', {'file_type': 'stl', 'process': False}),
        ('merge', {'merge_tex': True, 'merge_norm': True, 'digits_vertex': 8}),
        ('simplify', {'face_count': 150000, 'aggression': 7}),
        ('export', {'file_type': 'stl'}),
    ]
    assert versions['numpy'] == '2.2.4'
    assert versions['trimesh'] == '5.1.1'
    assert versions['fast-simplification'] == '0.2.0'


def test_wrong_dependency_version_stops_before_processing(monkeypatch):
    calls, _ = fake_dependencies(monkeypatch, version='different')
    with pytest.raises(ValueError, match='versions'):
        conditioning._condition_bytes(b'raw', 2)
    assert calls == []


def test_nonfinite_source_mesh_stops_before_welding(monkeypatch):
    calls, _ = fake_dependencies(monkeypatch, bad_vertices=True)
    with pytest.raises(ValueError, match='finite'):
        conditioning._condition_bytes(b'raw', 2)
    assert [call[0] for call in calls] == ['load']
