"""Copy a hash-pinned YCB044 profile into a fresh portable private asset cache.

No meshes are processed and no model is constructed. Geometry and uncalibrated
physical assumptions stay exactly as declared in the supplied profile.
"""
import argparse
import hashlib
import json
from pathlib import Path


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def prepare(profile_path, output):
    profile_path, output = Path(profile_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Prepared output must be a fresh private directory')
    original = profile_path.read_bytes()
    profile = json.loads(original)
    if (not isinstance(profile, dict)
            or profile.get('schema') != 'YCB044_SCREWDRIVER_PROFILE_V1'
            or not isinstance(profile.get('source'), dict)
            or profile['source'].get('asset_id') != '044_flat_screwdriver'
            or profile.get('physically_calibrated') is not False):
        raise ValueError('An uncalibrated YCB044 screwdriver profile is required')
    parts = profile.get('parts')
    if not isinstance(parts, list) or not parts:
        raise ValueError('Profile needs collision parts')
    items = [(profile.get(role), 'source/'+name) for role, name in (
        ('visual_obj', 'visual'), ('texture', 'texture'), ('native_ply', 'native'))]
    items += [(part, f'parts/part_{i:03d}') for i, part in enumerate(parts)]
    copies = []
    for item, destination in items:
        if not isinstance(item, dict) or not isinstance(item.get('path'), str) or not item['path']:
            raise ValueError('Each asset needs a path and SHA-256')
        source = (profile_path.parent/item['path']).resolve()
        payload = source.read_bytes()
        if _sha(payload) != item.get('sha256'):
            raise ValueError('Asset SHA-256 mismatch: '+str(source))
        relative = destination+source.suffix
        copies.append((relative, payload))
        item['path'] = relative
    prepared = (json.dumps(profile, indent=2, ensure_ascii=False, allow_nan=False)+'\n').encode('utf8')
    receipt = {'schema': 'YCB044_PRIVATE_CACHE_PREPARATION_V1', 'private_only': True,
               'input_profile_sha256': _sha(original), 'output_profile_sha256': _sha(prepared),
               'copied_files': len(copies)}
    # Everything is verified before creating output. Copy the very same verified
    # bytes, without reopening mutable source files after verification.
    output.mkdir(parents=True, exist_ok=False)
    for relative, payload in copies:
        target = output/relative
        target.parent.mkdir(exist_ok=True)
        with target.open('xb') as handle:
            handle.write(payload)
    with (output/'profile.json').open('xb') as handle:
        handle.write(prepared)
    with (output/'preparation.json').open('x', encoding='utf8') as handle:
        json.dump(receipt, handle, indent=2)
        handle.write('\n')
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True, help='Existing hash-pinned YCB044 profile')
    parser.add_argument('--output', type=Path, required=True, help='New private cache directory, e.g. assets/screwdriver')
    args = parser.parse_args(argv)
    result = prepare(args.profile, args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
