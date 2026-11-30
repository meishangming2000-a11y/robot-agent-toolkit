"""Read the actual 500 Hz trace independently of controller stage labels."""

import gzip
import json
import math

import numpy as np


def audit_physics(path, make_adapter, expected_ticks):
    adapter = make_adapter()
    previous = float(adapter.data.time)
    count, peak, depth, errors = 0, 0., 0., []
    endpoints = []
    try:
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            for line in stream:
                record = json.loads(line)
                t = record['time_s']
                if not math.isfinite(t) or abs(t-previous-.002) > 1e-8 or record['sample']['time_s'] != t:
                    raise ValueError('500 Hz audit time gap or sample timestamp mismatch')
                previous = t
                for name, shape in [('qpos', adapter.data.qpos.shape), ('qvel', adapter.data.qvel.shape),
                                    ('ctrl', (27,)), ('qfrc_applied', adapter.data.qfrc_applied.shape),
                                    ('xfrc_applied', adapter.data.xfrc_applied.shape)]:
                    value = np.asarray(record[name])
                    if value.shape != shape or not np.isfinite(value).all():
                        raise ValueError('Invalid audit '+name)
                    if name.endswith('applied') and np.any(value):
                        raise ValueError('Unapproved applied object/robot force')
                for contact in record['contacts']:
                    force = np.asarray(contact['force'])
                    distance = contact['dist']
                    if force.shape != (6,) or not np.isfinite(force).all() or not math.isfinite(distance):
                        raise ValueError('Invalid measured contact')
                    peak, depth = max(peak, float(force[0])), max(depth, -distance)
                adapter.evaluator.update(record['sample'])
                count += 1
                if count % 25 == 0:
                    endpoints.append(np.r_[record['qpos'], record['qvel']])
        if count != expected_ticks:
            raise ValueError('500 Hz audit sample count mismatch')
    except (OSError, EOFError, ValueError, KeyError, TypeError) as exc:
        errors.append(f'{type(exc).__name__}: {exc}')
    finally:
        adapter.close()
    return {'verified': not errors and count == expected_ticks and count > 0,
            'errors': errors, 'samples': count, 'peak_normal_force_n': peak,
            'max_penetration_m': depth, 'evaluation': adapter.evaluator.summary()}, endpoints
