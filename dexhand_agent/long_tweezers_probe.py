"""Bounded CPU grasp search; all failed candidates remain in JSON."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .long_tweezers import LongTweezersRuntime, LongTweezersReference, _action


def probe(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for j3 in (.5, .7, .9):
        for j0 in (.5, 1.5, 2.5):
            dx, z = 0., .095
            curl = 1.5
            runtime = LongTweezersRuntime()
            rec = {"dx": dx, "z": z, "curl": curl, "press_j3":j3, "press_j0":j0}
            try:
                palm = runtime.data.body("tweezers").xpos + [dx, .025, z]
                for action in (_action("approach", 2., palm+[0, 0, .08], [0, 0, 1, 0]),
                               _action("descend", 1.5, palm)):
                    runtime.execute(action)
                targets = {f"rh_A_{f}J3": .8 for f in ("FF", "MF", "RF", "LF")}
                targets.update({f"rh_A_{f}J0": curl for f in ("FF", "MF", "RF", "LF")})
                targets.update(rh_A_THJ5=.9763313232421871, rh_A_THJ4=.9253804236340059,
                               rh_A_THJ3=0., rh_A_THJ2=0., rh_A_THJ1=.45)
                runtime.execute(_action("close", 1.5, targets=targets))
                runtime.execute(_action("lift", 1.8, runtime.data.site("palm_frame").xpos+[0, 0, .14]))
                runtime.execute(_action("hold", 2.2))
                ref = LongTweezersReference()
                for _ in range(3):
                    runtime.execute(ref._tip_pose(runtime.observe(), [.35, -.10, .35], "level", duration=2.5))
                rec["sample"] = runtime.physical_sample()
                rec["tips"] = {n:runtime.data.site(f"tweezer_tip_{n}_center").xpos.tolist() for n in ("reference", "moving")}
                rec["contact_pairs"] = []
                for cid, c in enumerate(runtime.data.contact):
                    names = [runtime.model.geom(int(g)).name for g in (c.geom1,c.geom2)]
                    if any(n in {"reference_handle", "moving_handle"} for n in names):
                        force = np.zeros(6)
                        mujoco.mj_contactForce(runtime.model, runtime.data, cid, force)
                        if force[0] > .01:
                            rec["contact_pairs"].append({"bodies":[runtime.model.body(runtime.model.geom_bodyid[int(g)]).name for g in (c.geom1,c.geom2)], "force_n":float(force[0])})
                runtime.execute(_action("press", 1.5, targets={"rh_A_FFJ3":j3, "rh_A_FFJ0":j0}))
                rec["pressed"] = runtime.physical_sample()
            except Exception as exc:
                rec["error"] = str(exc)
            runtime.close()
            records.append(rec)
            print(json.dumps(rec), flush=True)
            (out/"results.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True)
    probe(parser.parse_args().output)
