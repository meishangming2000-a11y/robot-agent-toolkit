import json

import pytest

from dexhand_agent import migration_batch as batch


def outcome(accepted=True, *, valid=True, qualified=True):
    return {'accepted': accepted,
            'validation': {'valid': valid, 'expert_qualified': qualified, 'errors': []},
            'summary': {'task_success': accepted, 'expert_qualified': qualified}}


def test_batch_retains_rejections_and_stops_at_accepted_target(tmp_path, monkeypatch):
    results = iter([outcome(False), outcome(), outcome()])
    calls = []

    def collect(output, task, **kwargs):
        calls.append((output, task, kwargs))
        output.mkdir()
        (output/'raw.txt').write_text('retained', encoding='utf8')
        return next(results)

    monkeypatch.setattr(batch, '_collect_episode', collect)
    root = tmp_path/'train'
    result = batch.collect_batch(root, 'scanned_screwdriver_v1', count=2,
                                 max_attempts=5, seed=1000, video_first=True)
    assert result['status'] == 'target_met'
    assert result['accepted_count'] == 2
    assert [a['accepted'] for a in result['attempts']] == [False, True, True]
    assert [c[2]['seed'] for c in calls] == [1000, 1001, 1002]
    assert [c[2]['video'] for c in calls] == [True, False, False]
    assert all(c[2]['split'] == 'train' for c in calls)
    assert all(c[2]['max_decisions'] == 400 and c[2]['max_control_steps'] == 2400 for c in calls)
    assert all((root/a['episode']/'raw.txt').read_text() == 'retained' for a in result['attempts'])
    assert json.loads((root/'index.json').read_text()) == result


def test_batch_never_counts_failed_validation_and_honors_budget(tmp_path, monkeypatch):
    results = iter([outcome(valid=False), outcome(qualified=False), outcome(False)])

    def collect(output, task, **kwargs):
        output.mkdir()
        return next(results)

    monkeypatch.setattr(batch, '_collect_episode', collect)
    result = batch.collect_batch(tmp_path/'budget', 'scanned_tweezers_v1',
                                 count=1, max_attempts=3)
    assert result['status'] == 'max_attempts'
    assert result['accepted_count'] == 0
    assert len(result['attempts']) == 3
    assert all(a['status'] == 'rejected' for a in result['attempts'])


def test_explicit_cases_forward_exact_resets_once_and_record_running_attempt(tmp_path, monkeypatch):
    root = tmp_path/'validation'
    cases = [{'seed': 1000000, 'perturbation': {'dx_m': .001}},
             {'seed': 1000001, 'perturbation': {'yaw_deg': -1.}}]
    forwarded = []

    def collect(output, task, **kwargs):
        index = json.loads((root/'index.json').read_text())
        assert index['attempts'][-1]['status'] == 'running'
        assert index['accepted_count'] == 0
        assert not output.exists()
        forwarded.append({'seed': kwargs['seed'], 'perturbation': kwargs['perturbation']})
        assert kwargs['split'] == 'validation'
        assert kwargs['max_decisions'] == 7
        assert kwargs['max_control_steps'] == 11
        output.mkdir()
        return outcome(False)

    monkeypatch.setattr(batch, '_collect_episode', collect)
    result = batch.collect_batch(root, 'scanned_tweezers_v1', count=1, max_attempts=8,
                                 split='validation', cases=cases,
                                 max_decisions=7, max_control_steps=11)
    assert result['status'] == 'cases_exhausted'
    assert len(result['attempts']) == 2
    assert forwarded == cases
    assert [{'seed': a['seed'], 'perturbation': a['perturbation']} for a in result['attempts']] == cases


def test_collector_exception_keeps_partial_files_and_continues(tmp_path, monkeypatch):
    calls = 0

    def collect(output, task, **kwargs):
        nonlocal calls
        calls += 1
        output.mkdir()
        (output/'partial.bin').write_bytes(b'raw\x00')
        if calls == 1:
            raise RuntimeError('render failed after partial output')
        return outcome()

    monkeypatch.setattr(batch, '_collect_episode', collect)
    root = tmp_path/'errors'
    result = batch.collect_batch(root, 'scanned_screwdriver_v1', count=1, max_attempts=2)
    first = result['attempts'][0]
    assert result['accepted_count'] == 1
    assert first['status'] == 'error' and not first['accepted']
    assert 'RuntimeError: render failed' in first['error']
    assert (root/first['episode']/'partial.bin').read_bytes() == b'raw\x00'
    receipt = json.loads((root/first['episode']/'batch_error.json').read_text())
    assert 'Traceback' in receipt['traceback']
    assert 'render failed' in receipt['error']


def test_startup_exception_creates_failure_receipt_and_uses_validation_seed_default(tmp_path, monkeypatch):
    def collect(output, task, **kwargs):
        assert kwargs['seed'] == 1000000
        assert kwargs['perturbation'] == {}
        raise ValueError('asset profile missing')

    monkeypatch.setattr(batch, '_collect_episode', collect)
    root = tmp_path/'startup'
    result = batch.collect_batch(root, 'scanned_screwdriver_v1', count=1,
                                 max_attempts=1, split='validation')
    assert result['status'] == 'max_attempts'
    assert result['accepted_count'] == 0
    assert (root/'attempts/000000/batch_error.json').is_file()


def test_malformed_collector_result_is_recorded_as_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, '_collect_episode', lambda *a, **kw: None)
    result = batch.collect_batch(tmp_path/'malformed', 'scanned_tweezers_v1',
                                 count=1, max_attempts=1)
    assert result['accepted_count'] == 0
    assert result['attempts'][0]['status'] == 'error'
    assert 'collector result' in result['attempts'][0]['error']


def test_interrupt_is_recorded_and_propagated_without_retry(tmp_path, monkeypatch):
    def collect(output, task, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(batch, '_collect_episode', collect)
    root = tmp_path/'interrupted'
    with pytest.raises(KeyboardInterrupt):
        batch.collect_batch(root, 'scanned_tweezers_v1', count=1, max_attempts=3)
    result = json.loads((root/'index.json').read_text())
    assert result['status'] == 'interrupted'
    assert result['accepted_count'] == 0
    assert len(result['attempts']) == 1
    assert result['attempts'][0]['status'] == 'interrupted'
    assert (root/result['attempts'][0]['episode']/'batch_error.json').is_file()


def test_existing_output_is_never_modified(tmp_path, monkeypatch):
    root = tmp_path/'existing'
    root.mkdir()
    (root/'index.json').write_text('original', encoding='utf8')
    with pytest.raises(FileExistsError):
        batch.collect_batch(root, 'scanned_tweezers_v1', count=1, max_attempts=1)
    assert (root/'index.json').read_text() == 'original'
    assert list(root.iterdir()) == [root/'index.json']


@pytest.mark.parametrize('kwargs', [
    {'count': 0}, {'max_attempts': 0}, {'seed': -1}, {'seed': True},
    {'split': 'typo'}, {'max_decisions': 0}, {'max_control_steps': 0},
    {'cases': []}, {'cases': [{'seed': 3, 'perturbation': []}]},
    {'cases': [{'seed': '3', 'perturbation': {}}]},
    {'cases': [{'seed': 3, 'perturbation': {}, 'typo': 1}]},
    {'cases': [{'seed': 3, 'perturbation': {'dx_m': float('nan')}}]},
])
def test_invalid_configuration_fails_before_output_creation(tmp_path, kwargs):
    config = {'count': 1, 'max_attempts': 2, **kwargs}
    root = tmp_path/'invalid'
    with pytest.raises(ValueError):
        batch.collect_batch(root, 'scanned_tweezers_v1', **config)
    assert not root.exists()


def test_cli_loads_cases_and_returns_failure_when_target_is_not_met(tmp_path, monkeypatch, capsys):
    def collect(output, task, **kwargs):
        output.mkdir()
        return outcome(False)

    monkeypatch.setattr(batch, '_collect_episode', collect)
    cases_path = tmp_path/'cases.json'
    cases_path.write_text(json.dumps([{'seed': 1000000, 'perturbation': {}}]))
    code = batch.main(['--task', 'scanned_tweezers_v1', '--output', str(tmp_path/'cli'),
                       '--count', '1', '--max-attempts', '2', '--split', 'validation',
                       '--cases', str(cases_path)])
    assert code == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed['status'] == 'cases_exhausted'
    assert printed['accepted_count'] == 0


def test_cli_returns_zero_only_when_target_is_met(tmp_path, monkeypatch, capsys):
    def collect(output, task, **kwargs):
        output.mkdir()
        return outcome()

    monkeypatch.setattr(batch, '_collect_episode', collect)
    code = batch.main(['--task', 'scanned_screwdriver_v1', '--output', str(tmp_path/'cli_success'),
                       '--count', '1', '--max-attempts', '3'])
    assert code == 0
    assert json.loads(capsys.readouterr().out)['accepted_count'] == 1
