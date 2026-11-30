"""Small held-20Hz grasp calibration grid, retaining every candidate."""

import json
from pathlib import Path

from .long_tweezers import LongTweezersRuntime, _action
from .long_tweezers_evaluate import LongTweezersEvaluator
from .migration import FixedRateAdapter


def run(output, shard=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    results=[]
    if shard is None:
        cases=[(dx,.025,z) for dx in (0.,.015,.03,.045) for z in (.065,.08,.095,.11)]
    else:
        cases=[(dx,dy,z) for dx in (-.005,0.,.005) for dy in (.015,.025,.035,.045) for z in (.085,.09)]
        cases=cases[shard::3]
    for dx,dy,z in cases:
            r=LongTweezersRuntime()
            e=LongTweezersEvaluator(r.initial_height_m,r.initial_object_height_m,r.initial_object_position_m,r.initial_sample)
            a=FixedRateAdapter(r,e)
            rec={"dx":dx,"dy":dy,"z":z}
            def execute(action):
                for control in a.macro_controls(action):a.step(control)
            try:
                palm=r.data.body("tweezers").xpos+[dx,dy,z]
                execute(_action("approach",2.,palm+[0,0,.08],[0,0,1,0]))
                execute(_action("descend",1.5,palm))
                targets={f"rh_A_{f}J3":.8 for f in ("FF","MF","RF","LF")}
                targets.update({f"rh_A_{f}J0":1.5 for f in ("FF","MF","RF","LF")})
                targets.update(rh_A_THJ5=.9763313232421871,rh_A_THJ4=.9253804236340059,
                               rh_A_THJ3=0.,rh_A_THJ2=0.,rh_A_THJ1=.45)
                execute(_action("close",3.,targets=targets))
                execute(_action("lift",1.8,r.data.site("palm_frame").xpos+[0,0,.14]))
                execute(_action("hold",2.2))
                rec.update(sample=r.physical_sample(),evaluation=e.summary(),peak_force_n=a.peak_force_n,
                           max_penetration_m=a.max_penetration_m)
            except Exception as exc:rec["error"]=str(exc)
            a.close()
            results.append(rec)
            (output/"results.json").write_text(json.dumps(results,indent=2))
            print(json.dumps(rec),flush=True)


if __name__=="__main__":
    import sys
    run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
