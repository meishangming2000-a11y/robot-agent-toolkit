"""CPU-only retained calibration/qualification runs (never creates a renderer)."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import traceback

import mujoco
import numpy as np

from .long_tweezers import LongTweezersRuntime, LongTweezersReference, long_tweezers_scene_xml
from .long_tweezers_evaluate import LongTweezersEvaluator


SOURCE_FILES = ("long_tweezers.py", "long_tweezers_evaluate.py", "runtime.py", "scene.py", "migration.py")


def run(output, perturbation=None, max_decisions=400, trace=False, fixed20hz=False, carry_j3=None, grasp_thumb_fraction=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    runtime = LongTweezersRuntime(perturbation=perturbation)
    (output / "scene.xml").write_text(long_tweezers_scene_xml(perturbation=perturbation))
    (output / "initial_state.json").write_text(json.dumps({
        "qpos":runtime.data.qpos.tolist(), "qvel":runtime.data.qvel.tolist(),
        "ctrl":runtime.data.ctrl.tolist(), "time_s":float(runtime.data.time)}))
    for name in SOURCE_FILES:
        (output / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    evaluator = LongTweezersEvaluator(runtime.initial_height_m, runtime.initial_object_height_m,
                                      runtime.initial_object_position_m, runtime.initial_sample)
    reference = LongTweezersReference()
    records = []
    controls, endpoints = [], []
    adapter = None
    if fixed20hz:
        from .migration import FixedRateAdapter
        adapter = FixedRateAdapter(runtime, evaluator)
    stream = gzip.open(output / "physical_500hz.jsonl.gz", "wt") if trace else None
    def audit(sample):
        if adapter is None:
            evaluator.update(sample)
        if stream:
            stream.write(json.dumps(sample, separators=(",", ":")) + "\n")
    runtime.on_sample = audit
    if adapter is not None:
        adapter.on_tick = audit
    error = None
    try:
        for index in range(max_decisions):
            obs = runtime.observe()
            action = reference.decide(obs)
            if carry_j3 is not None and "object_lift" in action["memory"]:
                for entry in action["targets"]:
                    if entry["actuator"] == "rh_A_FFJ3":
                        entry["value"] = carry_j3
            if grasp_thumb_fraction is not None and "close_rear" in action["memory"]:
                thumb = reference._thumb(grasp_thumb_fraction)
                for entry in action["targets"]:
                    if entry["actuator"] in thumb:
                        entry["value"] = thumb[entry["actuator"]]
            record = {"index": index, "observation": obs, "action": action}
            records.append(record)
            if adapter is None:
                runtime.execute(action)
            else:
                for control in adapter.macro_controls(action):
                    adapter.step(control)
                    controls.append(np.asarray(control).copy())
                    endpoints.append(np.r_[runtime.data.qpos, runtime.data.qvel])
            record["after"] = runtime.observe()
            print(index, action["memory"], json.dumps(record["after"]["contacts"]), flush=True)
            if action["operation"] == "finish":
                break
            runtime.samples.clear()
    except Exception:
        error = traceback.format_exc()
    finally:
        if stream:
            stream.close()
        runtime.close()
    summary = evaluator.summary()
    if adapter is not None:
        quality = {"complete":bool(adapter.quality_complete), "peak_contact_force_n":adapter.peak_force_n,
                   "max_penetration_m":adapter.max_penetration_m,
                   "passed":bool(adapter.quality_complete and adapter.peak_force_n <= 25 and adapter.max_penetration_m <= .002)}
        summary.update(quality=quality, evaluator_success=summary["success"])
        summary["success"] &= quality["passed"]
        np.savez_compressed(output/"controls_20hz.npz", controls=np.asarray(controls), endpoints=np.asarray(endpoints))
    summary.update(perturbation=perturbation or {}, controller_origin="calibrated local engineering reference",
                   error=error, completed_decisions=len(records), mujoco_version=mujoco.__version__,
                   control_mode="held_20hz" if adapter else "macro_500hz_interpolation")
    summary["calibration_overrides"] = {"carry_j3":carry_j3} if carry_j3 is not None else {}
    if grasp_thumb_fraction is not None:
        summary["calibration_overrides"]["grasp_thumb_fraction"] = grasp_thumb_fraction
    summary["success"] = bool(summary["success"] and error is None)
    for name in SOURCE_FILES:
        summary.setdefault("source_sha256", {})[name] = hashlib.sha256((output/name).read_bytes()).hexdigest()
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    with gzip.open(output / "decisions.json.gz", "wt") as decision_stream:
        json.dump(records, decision_stream, separators=(",", ":"))
    print(json.dumps(summary), flush=True)
    return summary


def run_six(output, fixed20hz=False):
    output=Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cases=[("x_plus_5mm", {"dx_m":.005}), ("x_minus_5mm", {"dx_m":-.005}),
           ("y_plus_5mm", {"dy_m":.005}), ("y_minus_5mm", {"dy_m":-.005}),
           ("yaw_plus_3deg", {"yaw_deg":3.}), ("yaw_minus_3deg", {"yaw_deg":-3.})]
    frozen={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in SOURCE_FILES}
    (output/"preregistered.json").write_text(json.dumps({"source_sha256":frozen,"cases":cases,
        "required_passes":5,"denominator":6,"failures_replaced":False},indent=2))
    results=[]
    for name,perturbation in cases:
        if any(hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()!=sha for n,sha in frozen.items()):
            raise RuntimeError("Candidate changed during frozen suite")
        results.append({"case":name,"result":run(output/name,perturbation,trace=True,fixed20hz=fixed20hz)})
    summary={"passed":sum(v["result"]["success"] for v in results),"denominator":6,
             "required_passes":5,"accepted":sum(v["result"]["success"] for v in results)>=5,
             "results":results,"source_sha256":frozen}
    (output/"summary.json").write_text(json.dumps(summary,indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--perturbation", type=json.loads, default=None)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--max-decisions", type=int, default=400)
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--fixed20hz", action="store_true")
    parser.add_argument("--carry-j3", type=float)
    parser.add_argument("--grasp-thumb-fraction", type=float)
    args = parser.parse_args()
    if args.suite:
        run_six(args.output,args.fixed20hz)
    else:
        run(args.output, args.perturbation, args.max_decisions, args.trace,args.fixed20hz,args.carry_j3,args.grasp_thumb_fraction)
