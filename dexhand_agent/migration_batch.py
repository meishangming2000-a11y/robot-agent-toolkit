"""Collect a bounded private batch, retaining every accepted and failed attempt."""

import argparse
import json
import os
from pathlib import Path
import traceback


SPLITS = ('train', 'validation')
DEFAULT_SEEDS = {'train': 1000, 'validation': 1000000}


def _collect_episode(*args, **kwargs):
    # Keep configuration inspection and --help independent of simulator imports.
    from .migration_collection import collect
    return collect(*args, **kwargs)


def _write_index(output, index):
    temporary = output/'index.json.tmp'
    with temporary.open('w', encoding='utf8') as handle:
        json.dump(index, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(output/'index.json')


def _positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(name+' must be a positive integer')


def _seed(value):
    if type(value) is not int or value < 0:
        raise ValueError('seed must be a nonnegative integer')
    return value


def collect_batch(output, task, *, count, max_attempts, seed=None, split='train',
                  cases=None, max_decisions=None, max_control_steps=None,
                  video_first=False):
    """Run cases once, stopping at the accepted target or declared attempt limit.

    Seeds identify resets; only task-supported explicit perturbations vary them.
    Episode acceptance is delegated to the collector and its strict validator.
    The output must be new; this runner never resumes or replaces an old batch.
    """
    max_decisions = (1024 if task=='scanned_tweezers_v1' else 400) if max_decisions is None else max_decisions
    max_control_steps = (3000 if task=='scanned_tweezers_v1' else 2400) if max_control_steps is None else max_control_steps
    for value, name in ((count, 'count'), (max_attempts, 'max_attempts'),
                        (max_decisions, 'max_decisions'),
                        (max_control_steps, 'max_control_steps')):
        _positive_integer(value, name)
    if split not in SPLITS:
        raise ValueError('split must be train or validation')
    if not isinstance(task, str) or not task:
        raise ValueError('task must be a registered migration task ID')
    if cases is not None:
        if seed is not None:
            raise ValueError('choose seed or explicit cases')
        if not isinstance(cases, list) or not cases:
            raise ValueError('cases must be a nonempty JSON list')
        resets = []
        for case in cases:
            if not isinstance(case, dict) or 'seed' not in case or set(case)-{'seed', 'perturbation'}:
                raise ValueError('each case needs seed and optional perturbation only')
            perturbation = case.get('perturbation', {})
            if not isinstance(perturbation, dict):
                raise ValueError('case perturbation must be a JSON object')
            resets.append({'seed': _seed(case['seed']), 'perturbation': perturbation})
        # Validate and copy the exact caller-supplied reset specifications.
        resets = json.loads(json.dumps(resets, allow_nan=False))
    else:
        seed = _seed(DEFAULT_SEEDS[split] if seed is None else seed)
        resets = None
    limit = min(max_attempts, len(resets)) if resets is not None else max_attempts
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'attempts').mkdir()
    index = {'schema': 'dexhand_migration_batch.v1', 'task': task, 'split': split,
             'target_accepted': count, 'max_attempts': max_attempts,
             'attempt_limit': limit, 'seed_start': seed, 'cases': resets,
             'backend': 'reference', 'max_decisions': max_decisions,
             'max_control_steps': max_control_steps, 'video_first': bool(video_first),
             'status': 'collecting', 'accepted_count': 0, 'attempts': []}
    _write_index(output, index)
    for number in range(limit):
        reset = resets[number] if resets is not None else {'seed': seed+number, 'perturbation': {}}
        attempt = {'attempt': number, 'episode': f'attempts/{number:06d}',
                   **json.loads(json.dumps(reset)), 'status': 'running', 'accepted': False}
        episode = output/attempt['episode']
        if episode.exists():
            raise FileExistsError(episode)
        index['attempts'].append(attempt)
        _write_index(output, index)
        try:
            result = _collect_episode(episode, task, backend='reference',
                                      seed=reset['seed'], perturbation=reset['perturbation'],
                                      split=split, max_decisions=max_decisions,
                                      max_control_steps=max_control_steps,
                                      video=bool(video_first and number == 0))
            if not isinstance(result, dict):
                raise ValueError('collector result must be a JSON object')
            json.dumps(result, allow_nan=False)
            validation = result.get('validation', {})
            accepted = (result.get('accepted') is True and isinstance(validation, dict)
                        and validation.get('valid') is True
                        and validation.get('expert_qualified') is True)
            attempt.update(result=result, accepted=accepted,
                           status='accepted' if accepted else 'rejected')
            index['accepted_count'] += int(accepted)
        except BaseException as exc:
            interrupted = not isinstance(exc, Exception)
            error = f'{type(exc).__name__}: {exc}'
            attempt.update(status='interrupted' if interrupted else 'error', error=error)
            # Preserve any collector output, including incomplete manifests/audits.
            episode.mkdir(exist_ok=True)
            with (episode/'batch_error.json').open('x', encoding='utf8') as handle:
                json.dump({'accepted': False, 'error': error,
                           'traceback': traceback.format_exc()}, handle, indent=2)
            if interrupted:
                index['status'] = 'interrupted'
                _write_index(output, index)
                raise
        _write_index(output, index)
        if index['accepted_count'] >= count:
            break
    index['status'] = ('target_met' if index['accepted_count'] >= count else
                       'cases_exhausted' if resets is not None and len(resets) < max_attempts
                       else 'max_attempts')
    _write_index(output, index)
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, help='Registered migration task ID')
    parser.add_argument('--output', type=Path, required=True, help='New private output directory')
    parser.add_argument('--count', type=int, required=True, help='Target number of accepted episodes')
    parser.add_argument('--max-attempts', type=int, required=True)
    parser.add_argument('--split', choices=SPLITS, default='train')
    reset = parser.add_mutually_exclusive_group()
    reset.add_argument('--seed', type=int, help='First seed; defaults to 1000 train / 1000000 validation')
    reset.add_argument('--cases', type=Path, help='JSON list of {seed, perturbation} reset cases; used once')
    parser.add_argument('--max-decisions', type=int)
    parser.add_argument('--max-control-steps', type=int)
    parser.add_argument('--video-first', action='store_true', help='Video the first attempt, including failure')
    args = parser.parse_args(argv)
    try:
        cases = json.loads(args.cases.read_text(encoding='utf8')) if args.cases else None
        result = collect_batch(args.output, args.task, count=args.count,
                               max_attempts=args.max_attempts, split=args.split,
                               seed=args.seed, cases=cases, max_decisions=args.max_decisions,
                               max_control_steps=args.max_control_steps,
                               video_first=args.video_first)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 0 if result['status'] == 'target_met' else 1


if __name__ == '__main__':
    raise SystemExit(main())
