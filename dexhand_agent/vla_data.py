"""Bounded, observation-before-action VLA episodes; no simulator imports.

Format ``dexhand-vla-stream-v1`` stores RGB frames as individual PNG files and
at most ``chunk_size`` state rows in each NPZ archive (never object arrays).
Archive fields ``privileged_start_*`` and ``metadata_json`` are audit data;
only :func:`iter_episode_rows` defines the student/training observation mapping.
Each complete row has 25 actual post-tick times/controls. An interrupted step
has a separate archive and frame and never becomes a student row. The manifest
contains SHA256/byte counts for every image, chunk, and supplied model binary.
Writers require new output directories; there is no append/overwrite mode.
"""

import hashlib
import gzip
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


FORMAT = "dexhand-vla-stream-v1"
MIGRATION_TASKS = ('legacy_hammer_egg', 'long_tweezers_transfer', 'two_pass_wrench', 'screwdriver',
                   'scanned_screwdriver_v1', 'scanned_tweezers_v1')
TASKS = ("hammer_button", "wrench_turn", "tweezers_transfer", "hammer_lift_hold", "hammer_egg") + MIGRATION_TASKS
SPLITS = ("development", "train", "validation", "final")
EXPERT_KINDS = ("existing_engineering_reference", "agent_tuned_engineering_reference")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_DT, _TICK_DT, _TICKS = .05, .002, 25


def _json_copy(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"not JSON serializable: {type(item).__name__}")
    return json.loads(json.dumps(value, default=convert, allow_nan=False))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _relative(path):
    candidate = Path(path)
    _require(isinstance(path, str) and path and not candidate.is_absolute()
             and not candidate.drive and ".." not in candidate.parts,
             "artifact path must be relative and remain in episode")
    return candidate


def _safe_path(root, path):
    candidate = (root / _relative(path)).resolve()
    _require(candidate.is_relative_to(root.resolve()), "artifact path escapes episode")
    return candidate


def _hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _descriptor(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": _hash_file(path),
            "bytes": path.stat().st_size}


def _validate_schema(value):
    _require(isinstance(value, dict), "schema must be a mapping")
    _require(value.get("robot_id") in ("panda-shadow", "public_panda_shadow"),
             "robot_id must identify public Panda + Shadow")
    for key, length in (("joint_names", 31), ("actuator_names", 27)):
        names = value.get(key, [])
        _require(isinstance(names, list) and len(names) == length
                 and all(isinstance(name, str) and name for name in names)
                 and len(set(names)) == length, f"{key} must contain {length} unique names")
    ranges = np.asarray(value.get("actuator_ctrlrange", []), dtype=np.float64)
    _require(ranges.shape == (27, 2) and np.isfinite(ranges).all()
             and (ranges[:, 0] <= ranges[:, 1]).all(), "invalid actuator_ctrlrange")
    _require(value.get("control_hz") == 20 and value.get("physics_hz") == 500,
             "VLA timing must be 20Hz control and 500Hz physics")


def _validate_provenance(value, schema):
    _require(isinstance(value, dict), "provenance must be a mapping")
    _require(value.get("task") in TASKS, "unknown provenance task")
    seed = value.get("seed")
    _require(type(seed) is int and seed >= 0, "seed must be a nonnegative integer")
    _require(value.get("split") in SPLITS, "invalid split")
    _require(isinstance(value.get("instruction"), str) and value["instruction"].strip(),
             "instruction is required")
    _require(value.get("robot_id") == schema["robot_id"], "provenance robot_id mismatch")
    teacher = value.get("teacher", {})
    _require(isinstance(teacher, dict) and isinstance(teacher.get("kind"), str)
             and teacher["kind"] and isinstance(teacher.get("revision"), str)
             and teacher["revision"], "teacher kind and revision are required")
    hashes = value.get("source_sha256", {})
    _require(isinstance(hashes, dict) and hashes and all(
        isinstance(k, str) and k and isinstance(v, str) and _HASH.fullmatch(v)
        for k, v in hashes.items()), "source_sha256 requires named SHA256 hashes")
    model = value.get("model_binary", {})
    _require(isinstance(model, dict) and isinstance(model.get("sha256"), str)
             and _HASH.fullmatch(model["sha256"]) and type(model.get("bytes")) is int
             and model["bytes"] > 0, "model_binary hash and byte count required")
    _relative(model.get("file", ""))


def _within(value, limit):
    return (isinstance(value, (float, int)) and not isinstance(value, bool)
            and np.isfinite(value) and 0 <= value <= limit)


def _egg_quality_failures(quality, rows):
    """Recompute pair maxima against fixed policy limits, never reported limits."""
    failures = []
    limits = {"peak_normal_force_n": 100., "max_penetration_m": .002,
              "other_contact_peak_normal_force_n": 25., "impact_pair_peak_normal_force_n": 100.}
    if quality.get("policy") != "hammer-egg-quality-v1" or quality.get("limits") != limits:
        failures.append("egg contact quality policy or limits mismatch")
    if quality.get("samples") != rows * _TICKS:
        failures.append("egg contact quality samples do not match recorded ticks")
    groups = quality.get("groups")
    if not isinstance(groups, list) or not groups:
        return failures + ["egg contact groups missing"]
    if type(quality.get("group_count")) is not int or quality["group_count"] != len(groups):
        failures.append("egg contact group count mismatch")
    seen, points, peak, depth, impact_seen = set(), 0, 0., 0., False
    for group in groups:
        if not isinstance(group, dict):
            failures.append("invalid egg contact group")
            continue
        ids, names = group.get("geom_ids"), group.get("geom_names")
        bodies, body_names = group.get("body_ids"), group.get("body_names")
        if (not isinstance(ids, list) or len(ids) != 2
                or not all(type(v) is int and v >= 0 for v in ids) or ids[0] == ids[1]
                or not isinstance(names, list) or len(names) != 2
                or not all(v is None or isinstance(v, str) and v for v in names)
                or not isinstance(bodies, list) or len(bodies) != 2
                or not all(type(v) is int and v >= 0 for v in bodies)
                or not isinstance(body_names, list) or len(body_names) != 2
                or not all(v is None or isinstance(v, str) and v for v in body_names)):
            failures.append("invalid egg contact group identity")
            continue
        pair = tuple(sorted(ids))
        if pair in seen:
            failures.append("duplicate egg contact group")
        seen.add(pair)
        count = group.get("contact_points")
        if type(count) is not int or count <= 0:
            failures.append("invalid egg contact point count")
        else:
            points += count
        impact = ("hammer_head" in names and any(n in ("egg_half_a", "egg_half_b") for n in names))
        impact_seen |= impact
        force, penetration = group.get("peak_normal_force_n"), group.get("max_penetration_m")
        if not _within(force, 100. if impact else 25.):
            failures.append("egg contact group peak_normal_force_n outside limit")
        if not _within(penetration, .002):
            failures.append("egg contact group max_penetration_m outside limit")
        if _within(force, float("inf")):
            peak = max(peak, force)
        if _within(penetration, float("inf")):
            depth = max(depth, penetration)
    if not impact_seen:
        failures.append("egg head impact contact group missing")
    if type(quality.get("contact_points")) is not int or quality["contact_points"] != points:
        failures.append("egg contact point total mismatch")
    for key, measured in (("peak_normal_force_n", peak), ("max_penetration_m", depth)):
        value = quality.get(key)
        if not _within(value, float("inf")) or abs(value - measured) > 1e-9:
            failures.append(f"egg contact quality {key} disagrees with groups")
    return failures


def _qualification(summary, provenance, rows, incomplete, recording_errors):
    failures = []
    for key in ("task_success", "expert_qualified", "finished", "terminal_stable", "valid_finish"):
        if summary.get(key) is not True:
            failures.append(f"{key} missing or false")
    if "error" not in summary or summary["error"] is not None:
        failures.append("error missing or non-null")
    if type(summary.get("rejected_actions")) is not int or summary["rejected_actions"] != 0:
        failures.append("rejected_actions missing or nonzero")
    if summary.get("truncated") is not False:
        failures.append("truncated missing or true")
    quality = summary.get("contact_quality", {})
    if not isinstance(quality, dict):
        quality = {}
    if quality.get("complete") is not True:
        failures.append("contact quality incomplete")
    samples = quality.get("samples")
    if type(samples) is not int or samples < rows * _TICKS or samples <= 0:
        failures.append("contact quality samples missing or insufficient")
    egg = provenance["task"] == "hammer_egg"
    for key, limit in (("peak_normal_force_n", 100. if egg else 25.), ("max_penetration_m", .002)):
        number = quality.get(key)
        if not _within(number, limit):
            failures.append(f"contact quality {key} missing or outside limit")
    if egg:
        failures.extend(_egg_quality_failures(quality, rows))
        evaluation = summary.get("original_evaluation")
        if not isinstance(evaluation, dict):
            evaluation = {}
        if type(evaluation.get("protocol_version")) is not int or evaluation["protocol_version"] != 2:
            failures.append("egg evaluation protocol_version must be 2")
        gates = evaluation.get("gates")
        for name in ("grasp_direction", "handle_grasp"):
            gate = gates.get(name) if isinstance(gates, dict) else None
            if not isinstance(gate, dict) or gate.get("passed") is not True:
                failures.append(f"egg {name} gate missing or false")
        teacher = provenance["teacher"]
        if (teacher["kind"] != "agent_tuned_engineering_reference"
                or not isinstance(teacher.get("lineage"), (str, dict)) or not teacher["lineage"]):
            failures.append("egg teacher must declare tuned engineering lineage")
    allowed = EXPERT_KINDS + (('online_codex_agent', 'explicit_local_feedback')
                             if provenance['task'] in MIGRATION_TASKS else ())
    if provenance["teacher"]["kind"] not in allowed:
        failures.append("teacher is not an engineering expert")
    if provenance['task'] in MIGRATION_TASKS:
        if summary.get('source_unchanged_during_collection') is not True:
            failures.append('migration source changed during collection')
        evaluation = summary.get('original_evaluation', {})
        replay = summary.get('dynamics_replay', {})
        if evaluation.get('task_id') != provenance['task'] or evaluation.get('success') is not True:
            failures.append('migration physical task gates missing or false')
        if replay.get('verified') is not True or replay.get('evaluation', {}).get('success') is not True:
            failures.append('migration dynamics replay missing or failed')
        audit = summary.get('independent_audit', {})
        if (audit.get('verified') is not True or audit.get('evaluation', {}).get('success') is not True
                or audit.get('samples') != rows*_TICKS):
            failures.append('migration independent 500Hz audit missing or failed')
        for key, limit in (('peak_normal_force_n', 25.), ('max_penetration_m', .002)):
            if not _within(audit.get(key), limit):
                failures.append('migration independent audit contact limit exceeded')
        from .qualification_v2 import METHOD, TASK_PROTOCOLS, qualification_version
        try:
            version = qualification_version(provenance)
        except ValueError as exc:
            failures.append(str(exc))
        else:
            if version == 2:
                for result in (evaluation, replay.get('evaluation', {}), audit.get('evaluation', {})):
                    if (type(result.get('protocol_version')) is not int
                            or result['protocol_version'] != TASK_PROTOCOLS[provenance['task']]):
                        failures.append('migration v2 task protocol mismatch')
                if (audit.get('fresh_trace_verified') is not True
                        or audit.get('source_model_initialization_match') is not True
                        or audit.get('method') != METHOD or audit.get('samples') != rows*_TICKS):
                    failures.append('migration v2 fresh 500Hz comparison missing or failed')
    if rows == 0:
        failures.append("no complete rows")
    if incomplete is not None or recording_errors:
        failures.append("recording contains an interrupted or rejected step")
    return failures


def _finite(value, shape, label, dtype=np.float64):
    result = np.array(value, dtype=dtype, copy=True)
    _require(result.shape == shape and np.isfinite(result).all(), f"invalid {label} shape or finite values")
    return result


class StreamingEpisodeWriter:
    """Stream one synchronous adapter. Call ``finalize`` even after a step error.

    A failed call blocks subsequent steps; finalize retains completed chunks,
    the failed step's before-frame/start state and all captured partial ticks.
    Images never accumulate in memory. State buffering is capped at 1024 rows
    and 64 MiB, including per-step metadata; the default chunk size is 64.
    The writer never closes the adapter and restores its callback on every call.
    """

    def __init__(self, output, schema, provenance, *, chunk_size=64, capture_overview=False):
        self.schema, self.provenance = _json_copy(schema), _json_copy(provenance)
        _validate_schema(self.schema)
        _validate_provenance(self.provenance, self.schema)
        _require(type(chunk_size) is int and 1 <= chunk_size <= 1024,
                 "chunk_size must be between 1 and 1024")
        _require(type(capture_overview) is bool and (not capture_overview
                 or self.provenance["task"] == "hammer_egg"), "overview capture requires hammer_egg")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "images").mkdir()
        (self.output / "chunks").mkdir()
        self._overview = [] if capture_overview else None
        if capture_overview:
            (self.output / "audit/overview").mkdir(parents=True)
        self.chunk_size = chunk_size
        self._rows, self._chunks, self._images = [], [], []
        self._count, self._buffer_bytes = 0, 0
        self._incomplete, self._last_end, self._image_shape = None, None, None
        self._errors, self._closed = [], False

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("episode already finalized")

    def _save_npz(self, relative, arrays):
        path = self.output / relative
        with path.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        return _descriptor(self.output, path)

    def _flush(self):
        if not self._rows:
            return
        arrays = {key: np.stack([row[key] for row in self._rows]) for key in self._rows[0]}
        item = self._save_npz(f"chunks/{len(self._chunks):06d}.npz", arrays)
        item.update({"start_row": self._count - len(self._rows), "rows": len(self._rows)})
        self._chunks.append(item)
        self._rows.clear()
        self._buffer_bytes = 0

    def record_step(self, adapter, action, metadata=None):
        """Observe, capture privileged start state, then execute exactly 25 ticks."""
        self._ensure_open()
        if self._errors:
            raise RuntimeError("cannot continue an interrupted episode; finalize it")
        start, ticks, image, overview = None, [], None, None
        try:
            _require(_json_copy(adapter.schema) == self.schema, "adapter schema mismatch")
            # Preserve original target precision for strict physical endpoints;
            # conversion to student float32 happens in iter_episode_rows only.
            action = _finite(action, (27,), "action")
            ranges = np.asarray(self.schema["actuator_ctrlrange"], dtype=np.float64)
            _require(((action >= ranges[:, 0]) & (action <= ranges[:, 1])).all(),
                     "action outside actuator range")
            metadata_json = json.dumps(_json_copy(metadata or {}), allow_nan=False)
            _require(len(metadata_json.encode("utf-8")) <= 64 * 1024, "step metadata exceeds 64 KiB")
            time_s = float(adapter.data.time)
            _require(np.isfinite(time_s), "non-finite simulation time")
            if self._last_end is not None:
                _require(abs(time_s - self._last_end) <= 1e-8, "unrecorded physics between actions")
            observation = adapter.observe_student()
            _require(float(adapter.data.time) == time_s, "observe_student advanced physics")
            state = _finite(observation["observation.state"], (31,), "student state", np.float32)
            rgb = observation["observation.images.front"]
            _require(isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.ndim == 3
                     and rgb.shape[2] == 3 and 0 < min(rgb.shape[:2]) <= max(rgb.shape[:2]) <= 4096,
                     "image must be uint8 HxWx3")
            if self._image_shape is None:
                self._image_shape = list(rgb.shape)
            _require(list(rgb.shape) == self._image_shape, "image shape changed during episode")
            start = {"time_s": np.array(time_s), "dt": np.array(_DT), "state": state,
                     "action": action, "metadata_json": np.array(metadata_json)}
            for name in ("qpos", "qvel", "ctrl", "act", "mocap_pos", "mocap_quat",
                         "qfrc_applied", "xfrc_applied", "userdata"):
                if hasattr(adapter.data, name):
                    value = np.array(getattr(adapter.data, name), dtype=np.float64, copy=True)
                    _require(value.size <= 32768 and np.isfinite(value).all(), f"invalid privileged {name}")
                    start[f"privileged_start_{name}"] = value
            _require("privileged_start_qpos" in start and "privileged_start_qvel" in start,
                     "privileged qpos and qvel required")
            egg_task = self.provenance["task"] in ("hammer_egg", "legacy_hammer_egg")
            qualification = self.provenance.get('qualification', {})
            migration_v2 = (self.provenance['task'] in MIGRATION_TASKS
                and isinstance(qualification, dict) and type(qualification.get('version')) is int
                and qualification['version'] == 2)
            if egg_task or migration_v2:
                active = np.array(adapter.data.eq_active, copy=True)
                _require(active.ndim == 1 and (not egg_task or active.size > 0)
                         and np.isin(active, [0, 1]).all(),
                         "invalid privileged eq_active")
                start["privileged_start_eq_active"] = active.astype(np.bool_)
            image_path = self.output / "images" / f"{self._count:08d}.png"
            with image_path.open("xb") as handle:
                Image.fromarray(rgb).save(handle, format="PNG")
            image = _descriptor(self.output, image_path)
            if self._overview is not None:
                audit_rgb = adapter.runtime.render(camera="overview", width=960, height=720)
                _require(float(adapter.data.time) == time_s, "overview render advanced physics")
                _require(isinstance(audit_rgb, np.ndarray) and audit_rgb.dtype == np.uint8
                         and audit_rgb.shape == (720, 960, 3), "invalid overview RGB frame")
                audit_path = self.output / "audit/overview" / f"{self._count:08d}.png"
                with audit_path.open("xb") as handle:
                    Image.fromarray(audit_rgb).save(handle, format="PNG")
                overview = {**_descriptor(self.output, audit_path),
                            "row_index": self._count, "time_s": time_s}
            previous = getattr(adapter, "on_tick", None)

            def capture(sample):
                _require(len(ticks) < _TICKS, "step exceeded 25 physics ticks")
                tick_time = float(adapter.data.time)
                ctrl = _finite(adapter.data.ctrl, (27,), "tick controls")
                ticks.append((tick_time, ctrl))
                _require(np.isfinite(tick_time), "non-finite tick time")
                if previous is not None:
                    previous(sample)

            adapter.on_tick = capture
            try:
                adapter.step(action.copy())
            finally:
                adapter.on_tick = previous
            _require(len(ticks) == _TICKS, "step must advance exactly 25 physics ticks")
            tick_times = np.array([tick[0] for tick in ticks])
            tick_ctrl = np.stack([tick[1] for tick in ticks])
            _require(np.allclose(tick_times, time_s + np.arange(1, 26) * _TICK_DT,
                                 rtol=0, atol=1e-8), "physics tick timing mismatch")
            _require(abs(float(adapter.data.time) - time_s - _DT) <= 1e-8,
                     "control step timing mismatch")
            _require(np.allclose(tick_ctrl, action, rtol=0, atol=1e-7),
                     "actual tick controls differ from held action")
            start.update({"tick_time_s": tick_times, "tick_ctrl": tick_ctrl})
            cost = sum(value.nbytes for value in start.values())
            _require(cost <= 64 * 1024**2, "state row exceeds 64 MiB")
            if self._buffer_bytes + cost > 64 * 1024**2:
                self._flush()
            self._rows.append(start)
            self._buffer_bytes += cost
            self._images.append(image)
            if self._overview is not None:
                self._overview.append(overview)
            self._count += 1
            self._last_end = time_s + _DT
            if len(self._rows) >= self.chunk_size:
                self._flush()
            return self._count - 1
        except Exception as exc:
            self._errors.append(str(exc))
            self._incomplete = {"row_index": self._count, "error": str(exc),
                                "error_type": type(exc).__name__, "ticks": len(ticks),
                                "image": image}
            if overview is not None:
                self._incomplete["overview"] = overview
            if start is not None:
                start.update({"tick_time_s": np.array([tick[0] for tick in ticks]),
                              "tick_ctrl": np.array([tick[1] for tick in ticks]).reshape(-1, 27)})
                self._incomplete["chunk"] = self._save_npz("chunks/incomplete.npz", start)
            raise

    def finalize(self, summary, *, physics_audit=None, terminal_state=None):
        """Write immutable manifest, preserving original summary and failed attempts."""
        self._ensure_open()
        summary = _json_copy(summary)
        _require(isinstance(summary, dict), "summary must be a mapping")
        self._flush()
        model = self.provenance["model_binary"]
        artifact = {"path": model["file"], "sha256": model["sha256"], "bytes": model["bytes"]}
        failures = _qualification(summary, self.provenance, self._count, self._incomplete, self._errors)
        manifest = {"format": FORMAT, "schema": self.schema, "provenance": self.provenance,
                    "rows": self._count, "chunk_size": self.chunk_size,
                    "image_shape": self._image_shape, "images": self._images,
                    "chunks": self._chunks, "artifacts": [artifact],
                    "incomplete_step": self._incomplete, "recording_errors": self._errors,
                    "outcome": {"accepted": not failures, "label": "accepted" if not failures else "failed",
                                "summary": summary, "qualification_failures": failures}}
        if self._overview is not None:
            manifest["demonstrator_audit"] = {"camera": "overview", "image_shape": [720, 960, 3],
                "source_sha256": self.provenance["source_sha256"], "frames": self._overview}
        if physics_audit is not None:
            manifest["physics_audit"] = _json_copy(physics_audit)
        if terminal_state is not None:
            manifest["terminal_state"] = _json_copy(terminal_state)
        if self.provenance["task"] == "hammer_egg":
            last_tick_time = None
            try:
                _require(physics_audit is not None, "egg physics audit missing")
                _verify_file(self.output, physics_audit)
                first_time = None if self._last_end is None else self._last_end - self._count * _DT
                last_tick_time = _validate_physics_audit(self.output, manifest, first_time)
            except (ValueError, TypeError, KeyError, OSError, EOFError) as exc:
                failures.append(str(exc))
                manifest["outcome"].update(accepted=False, label="failed")
            try:
                _require(terminal_state is not None, "egg terminal state missing")
                _verify_file(self.output, terminal_state)
                _validate_terminal_state(self.output, manifest, last_tick_time)
            except (ValueError, TypeError, KeyError, OSError, EOFError) as exc:
                failures.append(str(exc))
                manifest["outcome"].update(accepted=False, label="failed")
        # Invalid model provenance cannot qualify an episode, even before checker use.
        try:
            _verify_file(self.output, artifact)
        except (ValueError, OSError) as exc:
            failures.append(str(exc))
            manifest["outcome"].update(accepted=False, label="failed")
        with (self.output / "manifest.json").open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, allow_nan=False)
            handle.write("\n")
        self._closed = True
        return _json_copy(manifest)


def load_episode_manifest(path):
    """Read metadata only; use validate_episode for integrity/qualification checks."""
    root = Path(path)
    with (root / "manifest.json").open(encoding="utf-8") as handle:
        value = json.load(handle, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    _require(isinstance(value, dict) and value.get("format") == FORMAT, "unknown episode format")
    return value


def _verify_file(root, descriptor):
    path = _safe_path(root, descriptor["path"])
    _require(path.is_file(), f"missing artifact: {descriptor['path']}")
    _require(_hash_file(path) == descriptor["sha256"], f"hash mismatch: {descriptor['path']}")
    _require(path.stat().st_size == descriptor["bytes"], f"byte count mismatch: {descriptor['path']}")


def _validate_physics_audit(root, manifest, first_time):
    """Read the bounded 500 Hz audit stream without exposing it as student data."""
    audit = manifest.get("physics_audit")
    _require(isinstance(audit, dict) and audit.get("path") == "audit/physics.jsonl.gz"
             and audit.get("source_sha256") == manifest["provenance"]["source_sha256"],
             "egg physics audit source or path mismatch")
    incomplete = manifest["incomplete_step"]
    expected = manifest["rows"] * _TICKS + (incomplete["ticks"] if incomplete is not None else 0)
    _require(type(audit.get("samples")) is int and audit["samples"] == expected,
             "egg physics audit sample count mismatch")
    count, previous_time, broken = 0, first_time, False
    with gzip.open(_safe_path(root, audit["path"]), "rt", encoding="utf8") as handle:
        for line in handle:
            _require(count < expected, "egg physics audit has extra samples")
            record = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            _require(isinstance(record, dict), "invalid egg physics audit sample")
            time_s = record.get("time_s")
            _require(_within(time_s, float("inf")) and (previous_time is None
                     or abs(time_s - previous_time - _TICK_DT) <= 1e-8), "egg physics audit timing mismatch")
            sample, fracture = record.get("sample"), record.get("fracture")
            _require(isinstance(sample, dict) and sample.get("time_s") == time_s
                     and isinstance(fracture, dict) and type(fracture.get("broken")) is bool
                     and type(fracture.get("eq_active")) is bool
                     and fracture["eq_active"] is not fracture["broken"]
                     and sample.get("egg_broken") is fracture["broken"], "invalid egg fracture audit state")
            _require(not broken or fracture["broken"], "egg fracture audit reclosed the seam")
            broken = fracture["broken"]
            _finite(sample.get("head_pre_step_velocity_z_m_s"), (), "pre-impact head velocity")
            _finite(sample.get("egg_separation_increase_m"), (), "egg separation")
            halves = record.get("egg_halves")
            _require(isinstance(halves, dict), "egg half poses missing")
            for name in ("egg_half_a", "egg_half_b"):
                _require(isinstance(halves.get(name), dict), "egg half pose missing")
                _finite(halves[name].get("position_m"), (3,), "egg half world position")
                _finite(halves[name].get("quat_wxyz"), (4,), "egg half world quaternion")
            contacts = record.get("tick_contacts")
            _require(isinstance(contacts, list), "egg physics contact measurements missing")
            for contact in contacts:
                _require(isinstance(contact, dict), "invalid egg physics contact")
                ids = contact.get("geoms")
                _require(isinstance(ids, list) and len(ids) == 2
                         and all(type(v) is int and v >= 0 for v in ids), "invalid egg physics contact IDs")
                _finite(contact.get("force"), (6,), "measured contact force")
                _finite(contact.get("dist"), (), "measured contact distance")
            previous_time, count = time_s, count + 1
    _require(count == expected, "egg physics audit truncated")
    return previous_time


def _validate_terminal_state(root, manifest, last_tick_time):
    descriptor = manifest["terminal_state"]
    _require(descriptor.get("path") == "audit/terminal-state.npz", "invalid egg terminal state path")
    with np.load(_safe_path(root, descriptor["path"]), allow_pickle=False) as snapshot:
        _require(set(snapshot.files) == {"time_s", "qpos", "qvel", "ctrl", "act", "eq_active"},
                 "egg terminal state fields mismatch")
        _require(snapshot["time_s"].shape == () and np.issubdtype(snapshot["time_s"].dtype, np.number),
                 "terminal time must be a numeric scalar")
        time_s = float(_finite(snapshot["time_s"], (), "terminal time"))
        _require(time_s >= 0 and (last_tick_time is None or abs(time_s - last_tick_time) <= 1e-8),
                 "egg terminal time differs from final physics tick")
        for name in ("qpos", "qvel", "ctrl", "act"):
            value = snapshot[name]
            _require(value.ndim == 1 and np.issubdtype(value.dtype, np.number) and np.isfinite(value).all()
                     and (name == "act" or value.size > 0) and (name != "ctrl" or value.shape == (27,)),
                     f"invalid terminal {name}")
        active = snapshot["eq_active"]
        _require(active.ndim == 1 and active.size > 0 and active.dtype == np.bool_, "invalid terminal eq_active")


def _read_rows(root, manifest):
    ranges = np.asarray(manifest["schema"]["actuator_ctrlrange"], dtype=np.float64)
    task = manifest['provenance']['task']
    qualification = manifest['provenance'].get('qualification', {})
    migration_v2 = (task in MIGRATION_TASKS and isinstance(qualification, dict)
                    and type(qualification.get('version')) is int and qualification['version'] == 2)
    allow_empty_eq = migration_v2 and task != 'legacy_hammer_egg'
    count, last_time = 0, None
    for item in manifest["chunks"]:
        _require(item["start_row"] == count, "chunk start row mismatch")
        _require(type(item["rows"]) is int and 1 <= item["rows"] <= manifest["chunk_size"],
                 "chunk row count invalid")
        with np.load(_safe_path(root, item["path"]), allow_pickle=False) as chunk:
            required = ("time_s", "dt", "state", "action", "tick_time_s", "tick_ctrl",
                        "privileged_start_qpos", "privileged_start_qvel", "metadata_json")
            if task == "hammer_egg" or migration_v2:
                required += ("privileged_start_eq_active",)
            _require(all(key in chunk for key in required), "chunk fields missing")
            arrays = {key: chunk[key] for key in chunk.files}
            for key, value in arrays.items():
                _require(len(value) == item["rows"], f"chunk row shape invalid: {key}")
                if key == "privileged_start_eq_active":
                    _require(value.ndim == 2 and (allow_empty_eq or value.shape[1] > 0)
                             and value.dtype == np.bool_,
                             "invalid privileged eq_active schema")
                elif key != "metadata_json":
                    _require(np.issubdtype(value.dtype, np.number) and np.isfinite(value).all(),
                             f"non-finite/non-numeric chunk field: {key}")
            for index in range(item["rows"]):
                time_s, dt = float(arrays["time_s"][index]), float(arrays["dt"][index])
                state = _finite(arrays["state"][index], (31,), "state", np.float32)
                action = _finite(arrays["action"][index], (27,), "action")
                _require(((action >= ranges[:, 0]) & (action <= ranges[:, 1])).all(), "action outside range")
                _require(abs(dt - _DT) <= 1e-8, "row dt mismatch")
                if last_time is not None:
                    _require(abs(time_s - last_time - dt) <= 1e-8, "row time discontinuity")
                times = _finite(arrays["tick_time_s"][index], (25,), "tick times")
                controls = _finite(arrays["tick_ctrl"][index], (25, 27), "tick controls")
                _require(np.allclose(times, time_s + np.arange(1, 26) * _TICK_DT, atol=1e-8, rtol=0),
                         "25-tick timing mismatch")
                _require(np.allclose(controls, action, atol=1e-7, rtol=0), "25-tick action alignment mismatch")
                image_path = _safe_path(root, manifest["images"][count]["path"])
                with Image.open(image_path) as image:
                    _require(image.mode == "RGB", "image mode must be RGB")
                    rgb = np.array(image)
                _require(list(rgb.shape) == manifest["image_shape"] and rgb.dtype == np.uint8,
                         "image shape/dtype mismatch")
                # Audit original control precision before the student conversion.
                yield {"time_s": time_s, "image": rgb, "state": state,
                       "action": _finite(action, (27,), "student action", np.float32), "dt": dt,
                       "task": manifest["provenance"]["task"],
                       "instruction": manifest["provenance"]["instruction"]}
                last_time, count = time_s, count + 1
    _require(count == manifest["rows"] == len(manifest["images"]), "manifest row/image count mismatch")


def validate_episode(path):
    """Report recording validity separately from fail-closed expert qualification."""
    root, errors, failures, rows = Path(path), [], [], 0
    try:
        manifest = load_episode_manifest(root)
        _validate_schema(manifest["schema"])
        _validate_provenance(manifest["provenance"], manifest["schema"])
        _require(type(manifest["rows"]) is int and manifest["rows"] >= 0, "invalid row count")
        _require(type(manifest["chunk_size"]) is int and 1 <= manifest["chunk_size"] <= 1024,
                 "invalid chunk_size")
        model = manifest["provenance"]["model_binary"]
        _require(manifest["artifacts"] == [{"path": model["file"], "sha256": model["sha256"],
                                          "bytes": model["bytes"]}], "model artifact provenance mismatch")
        files = [*manifest["images"], *manifest["chunks"], *manifest["artifacts"]]
        archive = manifest['provenance'].get('source_archive')
        if archive is not None:
            files.append(archive)
        elif manifest['provenance']['task'] in MIGRATION_TASKS:
            failures.append('migration frozen source archive missing')
        physics_audit = manifest.get("physics_audit")
        if physics_audit is not None:
            files.append(physics_audit)
        terminal_state = manifest.get("terminal_state")
        if terminal_state is not None:
            files.append(terminal_state)
        audit = manifest.get("demonstrator_audit")
        if audit is not None:
            _require(isinstance(audit, dict) and audit.get("camera") == "overview"
                     and audit.get("image_shape") == [720, 960, 3]
                     and audit.get("source_sha256") == manifest["provenance"]["source_sha256"],
                     "overview audit source or schema mismatch")
            _require(isinstance(audit.get("frames"), list)
                     and len(audit["frames"]) == manifest["rows"], "overview audit row count mismatch")
            files.extend(audit["frames"])
        incomplete = manifest["incomplete_step"]
        if incomplete is not None:
            files.extend(incomplete[key] for key in ("image", "chunk", "overview") if incomplete.get(key))
        paths = [item["path"] for item in files]
        _require(len(paths) == len(set(paths)), "duplicate artifact paths")
        for item in files:
            _verify_file(root, item)
        first_time = None
        for row in _read_rows(root, manifest):
            if first_time is None:
                first_time = row["time_s"]
            if audit is not None:
                frame = audit["frames"][rows]
                _require(type(frame.get("row_index")) is int and frame["row_index"] == rows
                         and _within(frame.get("time_s"), float("inf"))
                         and abs(frame["time_s"] - row["time_s"]) <= 1e-9,
                         "overview audit timestamp mismatch")
                _require(frame["path"].startswith("audit/overview/"), "invalid overview audit path")
                with Image.open(_safe_path(root, frame["path"])) as image:
                    _require(image.mode == "RGB" and image.size == (960, 720), "invalid overview audit image")
            rows += 1
        if manifest["provenance"]["task"] == "hammer_egg":
            last_tick_time = None
            if physics_audit is not None:
                last_tick_time = _validate_physics_audit(root, manifest, first_time)
            else:
                failures.append("egg physics audit missing")
            if terminal_state is not None:
                _validate_terminal_state(root, manifest, last_tick_time)
            else:
                failures.append("egg terminal state missing")
        failures.extend(_qualification(manifest["outcome"]["summary"], manifest["provenance"],
                                       rows, incomplete, manifest["recording_errors"]))
        _require(manifest["outcome"]["accepted"] is (not failures), "accepted label conflicts with evidence")
        _require(manifest["outcome"]["label"] == ("failed" if failures else "accepted"), "outcome label mismatch")
        if incomplete is not None and incomplete.get("chunk"):
            with np.load(_safe_path(root, incomplete["chunk"]["path"]), allow_pickle=False) as chunk:
                _require(chunk["tick_ctrl"].shape == (incomplete["ticks"], 27), "incomplete tick count mismatch")
                _require(chunk["tick_time_s"].shape == (incomplete["ticks"],), "incomplete times mismatch")
    except (ValueError, TypeError, KeyError, IndexError, OSError, EOFError) as exc:
        errors.append(str(exc))
    return {"valid": not errors, "expert_qualified": not errors and not failures,
            "errors": errors, "qualification_failures": failures, "rows": rows}


def iter_episode_rows(path, *, verify=True):
    """Yield finite normalization-ready student rows, never privileged archive fields.

    Integrity validation finishes before any row is yielded. Failed physical
    episodes can be iterated for audit; training must additionally require an
    accepted outcome AND the train split. ``verify=False`` skips hashes only;
    row shapes/timing/path containment are still enforced.
    """
    root = Path(path)
    if verify:
        result = validate_episode(root)
        _require(result["valid"], "; ".join(result["errors"]))
    manifest = load_episode_manifest(root)
    _validate_schema(manifest["schema"])
    _validate_provenance(manifest["provenance"], manifest["schema"])
    yield from _read_rows(root, manifest)
