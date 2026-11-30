"""I/O and failure controls only; no simulator, renderer or actor launch."""
import gzip
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dexhand_agent import study_collection as collection
from tools import check_study


class TinyEvaluator:
    def __init__(self, *args): pass
    def update(self, sample): pass
    def summary(self): return {"success": True}


class TinyAdapter:
    def __init__(self):
        self.model = SimpleNamespace(neq=0)
        self.data = SimpleNamespace(time=0., qpos=np.zeros(31), qvel=np.zeros(31),
            ctrl=np.zeros(27), qfrc_applied=np.zeros(31), xfrc_applied=np.zeros((2, 6)), eq_active=np.zeros(0))
        self.evaluator = TinyEvaluator()
        self.schema = {"joint_names": [f"joint{i}" for i in range(31)], "actuator_names": [f"a{i}" for i in range(27)]}
        self.physics_ticks = 0
        self.on_tick = None
        self.closed = False
        self.runtime = self
        self.asset_spec = {}
        self._qadr = np.arange(31)
        self.last_result = {}
    def physical_sample(self): return {"time_s": self.data.time}
    def observe(self): return {"time_s": self.data.time, "robot": {}, "last_action": self.last_result}
    def render(self, *args, **kw): return np.zeros((2, 2, 3), dtype=np.uint8)
    def macro_controls(self, action):
        if action["operation"] == "invalid": raise collection.InvalidAction("injected rejection")
        return [] if action["operation"] == "finish" else [np.full(27, .9763313232421871)]
    def step(self, target):
        self.data.ctrl[:] = target
        for _ in range(25):
            self.data.time += .002
            self.data.qpos[:27] += target * .002
            self.physics_ticks += 1
            self.evaluator.update(self.physical_sample())
            if self.on_tick: self.on_tick(self.physical_sample())
    def close(self): self.closed = True


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    made = []
    def make(*args, **kw):
        adapter = TinyAdapter()
        made.append(adapter)
        return adapter
    monkeypatch.setattr(collection, "make_adapter", make)
    monkeypatch.setattr(check_study, "make_adapter", make)
    monkeypatch.setattr(collection, "model_bytes", lambda adapter: b"tiny-model")
    monkeypatch.setattr(check_study, "model_bytes", lambda adapter: b"tiny-model")
    monkeypatch.setattr(collection, "contacts", lambda adapter: [])
    monkeypatch.setattr(check_study, "contacts", lambda adapter: [])
    monkeypatch.setattr(check_study, "StudyEvaluator", TinyEvaluator)
    monkeypatch.setattr(collection, "asset_bindings", lambda adapter: {})
    monkeypatch.setattr(check_study, "asset_bindings", lambda adapter: {})
    protocol = {"protocol_id": "synthetic_io_test", "freeze": {"actor": {
        "model": "test_double", "reasoning_effort": "test_double", "version": "test_double"}},
        "tasks": [{"task_id": "spoon_scoop_transfer", "workflow": "Synthetic I/O fixture only"}]}
    monkeypatch.setattr(collection, "validate_protocol", lambda *args: protocol)
    monkeypatch.setattr(check_study, "validate_protocol", lambda *args: protocol)
    asset_manifest = tmp_path / "synthetic-asset-cache.json"
    collection.write_json(asset_manifest, {"assets": {"031_spoon": {
        "object_id": "031_spoon", "visual_obj": "synthetic.obj"}}})
    monkeypatch.setattr(collection, "MANIFEST", asset_manifest)
    monkeypatch.setattr(collection, "actor_images", lambda adapter, folder, sequence: [])
    class Backend:
        def __init__(self, *args, **kw): self.timeout_s = 1
        def decide(self, request, images):
            return {"operation": "hold" if request["sequence"] == 0 else "finish"}
    monkeypatch.setattr(collection, "FileBackend", Backend)
    return made


def test_collect_native_float64_controls_and_independent_full_tick_replay(tmp_path, tiny):
    episode = tmp_path / "episode"
    result = collection.collect(episode, "spoon_scoop_transfer", arm="A")
    assert result["accepted"], result
    assert all(adapter.closed for adapter in tiny)
    assert len(tiny) == 2  # Collection and exactly one fresh controls-only replay.
    manifest = json.loads((episode / "manifest.json").read_text())
    data = np.load(episode / manifest["chunks"][0]["path"], allow_pickle=False)
    assert data["control"].dtype == np.float64
    assert data["control"][0, 0] == .9763313232421871
    assert data["joints"].shape == (1, 31)
    assert data["endpoint"].shape == (1, 62)
    with gzip.open(episode / "audit/physics.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 25
    assert {"qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied", "contacts"} <= rows[0].keys()
    assert result["verification"]["raw_samples"] == 25


def test_renderer_start_failure_keeps_manifest_summary_and_closes_runtime(tmp_path, tiny, monkeypatch):
    def fail(*args): raise RuntimeError("injected renderer startup")
    monkeypatch.setattr(collection, "actor_images", fail)
    episode = tmp_path / "episode"
    result = collection.collect(episode, "spoon_scoop_transfer", arm="A")
    assert not result["accepted"]
    assert "injected renderer" in result["error"]
    assert (episode / "manifest.json").exists()
    assert (episode / "summary.json").exists()
    assert all(adapter.closed for adapter in tiny)


def test_choice_budget_retains_truncated_failure(tmp_path, tiny):
    result = collection.collect(tmp_path / "episode", "spoon_scoop_transfer", arm="A", max_choices=1)
    assert not result["accepted"]
    assert result["truncated"]
    assert result["choices"] == 1


def test_independent_checker_detects_changed_source_archive(tmp_path, tiny):
    episode = tmp_path / "episode"
    collection.collect(episode, "spoon_scoop_transfer", arm="A")
    with (episode / "audit/source.zip").open("ab") as stream: stream.write(b"drift")
    checked = check_study.verify_episode(episode)
    assert not checked["verified"]
    assert any("source" in error for error in checked["errors"])


def test_independent_checker_rejects_float32_control_archive(tmp_path, tiny):
    episode = tmp_path / "episode"
    collection.collect(episode, "spoon_scoop_transfer", arm="A")
    chunk = next((episode / "chunks").glob("*.npz"))
    with np.load(chunk, allow_pickle=False) as data: values = {key: data[key] for key in data}
    values["control"] = values["control"].astype(np.float32)
    np.savez_compressed(chunk, **values)
    manifest = json.loads((episode / "manifest.json").read_text())
    manifest["chunks"][0]["sha256"] = collection.digest(chunk.read_bytes())
    collection.write_json(episode / "manifest.json", manifest)
    checked = check_study.verify_episode(episode)
    assert not checked["verified"]
    assert "float64" in checked["errors"][0]


def test_independent_checker_rejects_applied_force_even_if_sample_omits_it(tmp_path, tiny):
    episode = tmp_path / "episode"
    collection.collect(episode, "spoon_scoop_transfer", arm="A")
    path = episode / "audit/physics.jsonl.gz"
    with gzip.open(path, "rt") as stream: rows = [json.loads(line) for line in stream]
    rows[0]["xfrc_applied"][0][0] = 1.
    with gzip.open(path, "wt") as stream:
        for row in rows: stream.write(json.dumps(row) + "\n")
    manifest = json.loads((episode / "manifest.json").read_text())
    manifest["physics_sha256"] = collection.digest(path.read_bytes())
    collection.write_json(episode / "manifest.json", manifest)
    checked = check_study.verify_episode(episode)
    assert not checked["verified"]
    assert "Unauthorized applied force" in checked["errors"][0]


def test_forbids_overwriting_previous_attempt(tmp_path, tiny):
    episode = tmp_path / "episode"
    collection.collect(episode, "spoon_scoop_transfer", arm="A")
    with pytest.raises(FileExistsError): collection.collect(episode, "spoon_scoop_transfer", arm="B")


@pytest.mark.parametrize("field", ["endpoint", "joints", "time_s"])
def test_checker_rejects_state_or_time_tampering_after_rehash(tmp_path, tiny, field):
    episode = tmp_path / "episode"
    collection.collect(episode, "spoon_scoop_transfer", arm="A")
    chunk = next((episode / "chunks").glob("*.npz"))
    with np.load(chunk, allow_pickle=False) as data: values = {key: data[key] for key in data}
    values[field].flat[0] += .01
    np.savez_compressed(chunk, **values)
    manifest = json.loads((episode / "manifest.json").read_text())
    manifest["chunks"][0]["sha256"] = collection.digest(chunk.read_bytes())
    collection.write_json(episode / "manifest.json", manifest)
    assert not check_study.verify_episode(episode)["verified"]


def test_actor_timeout_retains_requested_failure_with_zero_commands(tmp_path, tiny, monkeypatch):
    class Backend:
        def __init__(self, *args, **kw): self.timeout_s = 1.
        def decide(self, request, images): raise TimeoutError("injected actor timeout")
    monkeypatch.setattr(collection, "FileBackend", Backend)
    result = collection.collect(tmp_path / "episode", "spoon_scoop_transfer", arm="A")
    assert not result["accepted"]
    assert result["choices"] == 1
    assert result["commands"] == 0
    assert "injected actor timeout" in result["error"]
    assert all(adapter.closed for adapter in tiny)


def test_replay_uses_immutable_manifest_snapshot_when_source_cache_changes(tmp_path, tiny):
    episode = tmp_path / "episode"
    collection.collect(episode, "spoon_scoop_transfer", arm="A")
    collection.write_json(collection.MANIFEST, {"changed_other_cache_entries": True})
    assert check_study.verify_episode(episode)["accepted"]
    collection.write_json(episode / "asset-manifest.json", {"mutated": True})
    result = check_study.verify_episode(episode)
    assert not result["verified"]
    assert "snapshot changed" in result["errors"][0]


def test_rejected_zero_progress_command_recovers_but_stays_counted(tmp_path, tiny, monkeypatch):
    seen = []
    class Backend:
        def __init__(self, *args, **kw): self.timeout_s = 1.
        def decide(self, request, images):
            seen.append(request)
            return {"operation": ("invalid", "hold", "finish")[request["sequence"]]}
    monkeypatch.setattr(collection, "FileBackend", Backend)
    episode = tmp_path / "episode"
    result = collection.collect(episode, "spoon_scoop_transfer", arm="A")
    assert result["accepted"]
    assert result["choices"] == result["commands"] == 3
    assert result["rejected_commands"] == 1
    assert result["physics_ticks"] == 25
    assert seen[0]["observation"]["time_s"] == seen[1]["observation"]["time_s"] == 0.
    assert seen[1]["observation"]["last_action"]["status"] == "rejected"
    decisions = json.loads((episode / "audit/decisions.json").read_text())
    assert decisions[0]["status"] == "rejected"
    assert "injected rejection" in decisions[0]["error"]


def test_arms_have_identical_packet_except_added_guide(tmp_path, tiny, monkeypatch):
    seen = []
    class Backend:
        def __init__(self, *args, **kw): self.timeout_s = 1.
        def decide(self, request, images):
            seen.append(request)
            return {"operation": "hold" if request["sequence"] == 0 else "finish"}
    monkeypatch.setattr(collection, "FileBackend", Backend)
    collection.collect(tmp_path / "A", "spoon_scoop_transfer", arm="A")
    collection.collect(tmp_path / "B", "spoon_scoop_transfer", arm="B")
    a, b = seen[0].copy(), seen[2].copy()
    assert a.pop("generic_guide") is None
    assert "Generic tool-use workflow" in b.pop("generic_guide")
    a.pop("request_id"); b.pop("request_id")
    assert a == b


def test_frozen_protocol_required_and_hash_budget_bindings_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="frozen --protocol"):
        collection.validate_protocol(None, "spoon_scoop_transfer", {}, "tiny", 48, 120., 1200.)
    path = tmp_path / "draft.json"
    collection.write_json(path, {"protocol_state": "draft"})
    with pytest.raises(ValueError, match="not frozen"):
        collection.validate_protocol(path, "spoon_scoop_transfer", {}, "tiny", 48, 120., 1200.)
    contract = {"task_id": "spoon_scoop_transfer", "asset_qualified": True}
    budgets = {"online_choices": 48, "simulated_time_s": 120., "actor_wall_time_s": 1200.}
    sources = collection.source_bindings()
    asset_path = tmp_path / "assets.json"
    collection.write_json(asset_path, {"assets": {}})
    freeze = {"code_file_sha256": sources, "compiled_model_sha256_by_task": {contract["task_id"]: "tiny"},
        "asset_manifest_sha256": collection.digest(asset_path.read_bytes()),
        "evaluator_sha256": sources["dexhand_agent/study_evaluate.py"],
        "generic_guide_sha256": collection.digest(collection.GUIDE.read_bytes()),
        "contract_sha256_by_task": {contract["task_id"]: collection.digest(collection.canonical(contract))},
        "budgets_sha256": collection.digest(collection.canonical(budgets)), "frozen_at_utc": "synthetic test",
        "actor": {"model": "test", "reasoning_effort": "test", "version": "test"}}
    value = {"protocol_state": "frozen", "tasks": [contract], "freeze": freeze, "budgets": budgets}
    collection.write_json(path, value)
    assert collection.validate_protocol(path, contract["task_id"], sources, "tiny", 48, 120., 1200., asset_path)
    with pytest.raises(ValueError, match="binding mismatch"):
        collection.validate_protocol(path, contract["task_id"], sources, "tiny", 47, 120., 1200., asset_path)
    with pytest.raises(ValueError, match="binding mismatch"):
        collection.validate_protocol(path, contract["task_id"], sources, "changedmodel", 48, 120., 1200., asset_path)


def test_adapter_resolves_relative_asset_paths_without_loading_a_model(tmp_path, monkeypatch):
    path = tmp_path / "relative.json"
    collection.write_json(path, {"assets": {"031_spoon": {"object_id": "031_spoon",
        "visual_obj": "source/scan.obj", "collision_objs": ["hulls/part.obj"]}}})
    runtime = TinyAdapter()
    def construct(task, *, seed, asset_spec):
        runtime.asset_spec = asset_spec
        return runtime
    monkeypatch.setattr(collection, "StudyRuntime", construct)
    monkeypatch.setattr(collection, "StudyEvaluator", TinyEvaluator)
    monkeypatch.setattr(collection, "FixedRateAdapter", lambda instance, evaluator, **kw: instance)
    result = collection.make_adapter("spoon_scoop_transfer", 7, path)
    assert result.asset_spec["visual_obj"] == str((tmp_path / "source/scan.obj").resolve())
    assert result.asset_spec["collision_objs"] == [str((tmp_path / "hulls/part.obj").resolve())]


def test_collector_uses_complete_independent_acceptance_not_only_physical_success(tmp_path, tiny, monkeypatch):
    monkeypatch.setattr(check_study, "verify_episode", lambda output: {
        "verified": True, "evaluation": {"success": True}, "accepted": False,
        "errors": ["synthetic budget refusal"]})
    result = collection.collect(tmp_path / "episode", "spoon_scoop_transfer", arm="A")
    assert not result["accepted"]
