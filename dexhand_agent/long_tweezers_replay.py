"""Fresh-reset replay of every retained held control, without the reference."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .long_tweezers import LongTweezersRuntime
from .long_tweezers_evaluate import LongTweezersEvaluator
from .migration import FixedRateAdapter, replay_controls


def replay_episode(episode):
    episode=Path(episode)
    report=episode/"independent_replay.json"
    if report.exists():
        raise FileExistsError(report)
    expected=json.loads((episode/"summary.json").read_text())
    for name,sha in expected["source_sha256"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=sha:
            raise RuntimeError(f"Replay source changed: {name}")
    holder={}
    def make_adapter():
        runtime=LongTweezersRuntime(perturbation=expected["perturbation"])
        evaluator=LongTweezersEvaluator(runtime.initial_height_m,runtime.initial_object_height_m,
                                        runtime.initial_object_position_m,runtime.initial_sample)
        adapter=FixedRateAdapter(runtime,evaluator)
        holder["adapter"]=adapter
        return adapter
    with np.load(episode/"controls_20hz.npz") as archive:
        result=replay_controls(make_adapter,archive["controls"].tolist(),archive["endpoints"])
    adapter=holder["adapter"]
    result["quality"]={"complete":bool(adapter.quality_complete),"peak_contact_force_n":adapter.peak_force_n,
                       "max_penetration_m":adapter.max_penetration_m}
    result["expected_evaluator_success"]=expected["evaluator_success"]
    result["evaluation_matches"]=result["evaluation"]["success"]==expected["evaluator_success"]
    result["controller_reexecuted"]=False
    report.write_text(json.dumps(result,indent=2))
    print(json.dumps({"episode":str(episode),"verified":result["verified"],
                      "max_state_error":result["max_state_error"],
                      "evaluation_matches":result["evaluation_matches"]}),flush=True)
    return result


if __name__=="__main__":
    import sys
    for path in sys.argv[1:]:
        replay_episode(path)
