"""Replay a retained physical grasp prefix, then test one bounded thumb input."""

import gzip
import json
from pathlib import Path

import numpy as np

from .long_tweezers import LongTweezersRuntime, _action
from .long_tweezers_evaluate import LongTweezersEvaluator
from .migration import FixedRateAdapter


def run(output, joint, change):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    source=Path("runs/migration/tweezers/fixed_nominal_018")
    decisions=json.load(gzip.open(source/"decisions.json.gz","rt"))
    count=round((decisions[13]["after"]["time_s"]-1)*20)
    controls=np.load(source/"controls_20hz.npz")["controls"][:count]
    runtime=LongTweezersRuntime()
    evaluator=LongTweezersEvaluator(runtime.initial_height_m,runtime.initial_object_height_m,
                                     runtime.initial_object_position_m,runtime.initial_sample)
    adapter=FixedRateAdapter(runtime,evaluator)
    result={"prefix":str(source),"prefix_control_rows":count,"joint":joint,"change_rad":change}
    def execute(action):
        for control in adapter.macro_controls(action):adapter.step(control)
    try:
        for control in controls:adapter.step(control)
        result["initial"]=runtime.observe()
        target=float(runtime.data.ctrl[runtime.actuator_ids[joint]]+change)
        execute(_action("thumb_probe",1.5,targets={joint:target}))
        execute(_action("settle",.5))
        result["pressed"]=runtime.observe()
        execute(_action("probe_lift",1.5,runtime.data.site("palm_frame").xpos+[0,0,.045]))
        execute(_action("lift_hold",1.))
        result["lifted"]=runtime.observe()
    except Exception as exc:
        result["error"]=str(exc)
    finally:
        result.update(evaluation=evaluator.summary(),peak_force_n=adapter.peak_force_n,
                      max_penetration_m=adapter.max_penetration_m)
        adapter.close()
    (output/"result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    import sys
    run(sys.argv[1],sys.argv[2],float(sys.argv[3]))
