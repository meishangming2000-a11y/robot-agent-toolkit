"""Bounded CPU-only calibration and retained physics audit; never renders."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .two_pass_wrench import TwoPassWrenchReference, TwoPassWrenchRuntime
from .two_pass_wrench_evaluate import TwoPassWrenchEvaluator


def run(output, perturbation=None, seed=0, fixed_rate=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    runtime = TwoPassWrenchRuntime(seed, perturbation)
    evaluator = TwoPassWrenchEvaluator(runtime.initial_height_m, runtime.initial_nut_angle_rad)
    reference = TwoPassWrenchReference()
    error = None
    steps = []
    controls, endpoints = [], []
    if fixed_rate:
        from .migration import FixedRateAdapter
        adapter = FixedRateAdapter(runtime, evaluator)
    try:
        with gzip.open(output/"physics.jsonl.gz", "wt", encoding="utf8") as audit:
            def record(sample):
                if not fixed_rate:
                    evaluator.update(sample)
                audit.write(json.dumps(sample, separators=(",", ":"))+"\n")
            if fixed_rate:
                adapter.on_tick = record
            else:
                runtime.on_sample = record
            for decision in range(80):
                observation = runtime.observe()
                action = reference.decide(observation)
                try:
                    if fixed_rate:
                        for target in adapter.macro_controls(action):
                            result = adapter.step(target)
                            controls.append(target.tolist())
                            endpoints.append(runtime.data.qpos.tolist()+runtime.data.qvel.tolist())
                        if action["operation"] == "finish":
                            result = {"status": "finished"}
                    else:
                        result = runtime.execute(action)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    result = {"status": "error", "error": error}
                step = {"decision": decision, "time_s": float(runtime.data.time), "action": action,
                        "result": result, "sample": runtime.physical_sample(),
                        "head_m": runtime.data.site("wrench_head_center").xpos.tolist()}
                steps.append(step)
                print(json.dumps({"decision": decision, "stage": action["memory"], "time": step["time_s"],
                                  "head": step["head_m"], "contacts": step["sample"]["hand_tool_contacts"],
                                  "jaw_n": step["sample"]["jaw_side_force_n"], "cw": step["sample"]["nut_cw_deg"], "error": error}), flush=True)
                if error or result["status"] == "finished":
                    break
        summary = evaluator.summary()
        summary.update({"error": error, "controller_origin": "calibrated_engineering_reference",
                        "control_hz": 20 if fixed_rate else 500,
                        "initial_height_m": runtime.initial_height_m,
                        "initial_nut_angle_rad": runtime.initial_nut_angle_rad,
                        "seed": seed, "perturbation": perturbation,
                        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            (Path(__file__).with_name("two_pass_wrench.py"), Path(__file__).with_name("two_pass_wrench_evaluate.py"))}})
        (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        (output/"decisions.json").write_text(json.dumps(steps, indent=2), encoding="utf8")
        if fixed_rate:
            summary["physical_quality"] = {"qualified": adapter.quality_complete and adapter.peak_force_n <= 25 and adapter.max_penetration_m <= .002,
                "max_contact_force_n": adapter.peak_force_n, "max_penetration_m": adapter.max_penetration_m}
            (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
            with gzip.open(output/"controls_endpoints.json.gz", "wt", encoding="utf8") as stream:
                json.dump({"schema": adapter.schema, "controls": controls, "endpoints": endpoints}, stream, separators=(",", ":"))
        return summary
    finally:
        runtime.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perturbation", default="null")
    parser.add_argument("--fixed20", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output, json.loads(args.perturbation), args.seed, args.fixed20), indent=2))
