import hashlib
import json
from pathlib import Path

import pytest

from tools import prepare_scanned_screwdriver as preparation


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def source_profile(tmp_path):
    source = tmp_path/'input'
    source.mkdir()
    descriptors = {}
    for role, name in [('visual_obj', 'visual.OBJ'), ('texture', 'texture.png'),
                       ('native_ply', 'native.ply'), ('blade', 'blade.obj')]:
        payload = (role+' synthetic bytes').encode()
        (source/name).write_bytes(payload)
        descriptors[role] = {'path': name, 'sha256': digest(payload), 'note': role}
    profile = {'schema': 'YCB044_SCREWDRIVER_PROFILE_V1',
               'source': {'asset_id': '044_flat_screwdriver', 'units': 'm',
                          'url': 'source metadata retained', 'archive_sha256': 'a'*64},
               'physically_calibrated': False, 'mass_kg': .0984,
               'assumptions': {'friction': 'unmeasured'},
               'native_to_tool': {'rotation': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
               **{role: descriptors[role] for role in ('visual_obj', 'texture', 'native_ply')},
               'parts': [{**descriptors['blade'], 'role': 'blade'},
                         {**descriptors['blade'], 'role': 'shaft'}]}
    path = source/'profile.json'
    path.write_text(json.dumps(profile), encoding='utf8')
    return path, profile


def test_copy_rewrites_only_paths_and_preserves_exact_bytes_and_metadata(tmp_path, source_profile):
    path, profile = source_profile
    # Both relative and absolute source paths are supported.
    profile['texture']['path'] = str(path.parent/profile['texture']['path'])
    path.write_text(json.dumps(profile), encoding='utf8')
    original = path.read_bytes()
    output = tmp_path/'cache'/'screwdriver'
    preparation.prepare(path, output)
    copied = json.loads((output/'profile.json').read_text())
    expected_names = ['source/visual.OBJ', 'source/texture.png', 'source/native.ply',
                      'parts/part_000.obj', 'parts/part_001.obj']
    old_items = [profile[k] for k in ('visual_obj', 'texture', 'native_ply')]+profile['parts']
    new_items = [copied[k] for k in ('visual_obj', 'texture', 'native_ply')]+copied['parts']
    for old, new, name in zip(old_items, new_items, expected_names):
        assert new['path'] == name
        assert {k: v for k, v in new.items() if k != 'path'} == {k: v for k, v in old.items() if k != 'path'}
        assert digest((output/name).read_bytes()) == old['sha256']
        new['path'] = old['path']
    assert copied == profile
    assert path.read_bytes() == original
    receipt = json.loads((output/'preparation.json').read_text())
    assert receipt['private_only'] is True
    assert receipt['input_profile_sha256'] == digest(original)
    assert receipt['output_profile_sha256'] == digest((output/'profile.json').read_bytes())
    assert receipt['copied_files'] == 5


@pytest.mark.parametrize('change', [
    lambda p: p.update(schema='other'),
    lambda p: p['source'].update(asset_id='other'),
    lambda p: p.update(physically_calibrated=True),
    lambda p: p.pop('physically_calibrated'),
    lambda p: p['parts'][-1].update(sha256='0'*64),
    lambda p: p['visual_obj'].update(sha256='not a hash'),
])
def test_invalid_profile_or_hash_is_rejected_before_output(tmp_path, source_profile, change):
    path, profile = source_profile
    change(profile)
    path.write_text(json.dumps(profile), encoding='utf8')
    output = tmp_path/'invalid'
    with pytest.raises(ValueError):
        preparation.prepare(path, output)
    assert not output.exists()


def test_existing_output_and_input_alias_are_never_modified(tmp_path, source_profile):
    path, _ = source_profile
    original = path.read_bytes()
    output = tmp_path/'existing'
    output.mkdir()
    sentinel = output/'keep.txt'
    sentinel.write_text('keep')
    for target in (output, path.parent, path):
        with pytest.raises(FileExistsError):
            preparation.prepare(path, target)
    assert path.read_bytes() == original
    assert sentinel.read_text() == 'keep'
    assert list(output.iterdir()) == [sentinel]


def test_copies_the_same_asset_bytes_that_were_hashed(tmp_path, source_profile, monkeypatch):
    path, _ = source_profile
    asset = path.parent/'visual.OBJ'
    actual_read = Path.read_bytes
    reads = []

    def read_once(candidate):
        if candidate == asset:
            reads.append(candidate)
            if len(reads) > 1:
                return b'changed after hash verification'
        return actual_read(candidate)

    monkeypatch.setattr(Path, 'read_bytes', read_once)
    output = tmp_path/'bound'
    preparation.prepare(path, output)
    assert len(reads) == 1
    assert (output/'source/visual.OBJ').read_bytes() == b'visual_obj synthetic bytes'


def test_late_io_failure_preserves_partial_output(tmp_path, source_profile, monkeypatch):
    path, _ = source_profile
    output = tmp_path/'partial'
    original_open = Path.open

    def failing_open(candidate, *args, **kwargs):
        if candidate == output/'source/texture.png' and args and args[0] == 'xb':
            raise OSError('injected write failure')
        return original_open(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', failing_open)
    with pytest.raises(OSError, match='injected'):
        preparation.prepare(path, output)
    assert (output/'source/visual.OBJ').read_bytes() == b'visual_obj synthetic bytes'
    assert not (output/'profile.json').exists()
    assert path.exists()


def test_cli_prepares_a_fresh_cache(tmp_path, source_profile, capsys):
    path, _ = source_profile
    output = tmp_path/'cli'
    assert preparation.main(['--profile', str(path), '--output', str(output)]) == 0
    assert json.loads(capsys.readouterr().out)['private_only'] is True
    assert (output/'profile.json').is_file()
