"""CPU-only engineering trial with retained errors, actions and 500 Hz audit."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .screwdriver import ScrewdriverRuntime, screwdriver_scene_xml
from .screwdriver_evaluate import ScrewdriverEvaluator
from .screwdriver_reference import ScrewdriverReference


def rollout(output, perturbation=None, max_decisions=100, fixed_rate=False):
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    runtime = ScrewdriverRuntime(perturbation=perturbation)
    evaluator = ScrewdriverEvaluator(runtime.initial_height_m, runtime.initial_rotor_angle_rad)
    reference = ScrewdriverReference()
    actions = []
    error = None
    controls, endpoints = [], []
    if fixed_rate:
        from .migration import FixedRateAdapter
        adapter = FixedRateAdapter(runtime, evaluator)
    try:
        with gzip.open(folder/'physical.jsonl.gz', 'wt', encoding='utf8') as stream:
            def record(row):
                if not fixed_rate:
                    evaluator.update(row)
                stream.write(json.dumps(row, separators=(',', ':'))+'\n')
            if fixed_rate:
                adapter.on_tick = record
            else:
                runtime.on_sample = record
            record(runtime.physical_sample())
            for _ in range(max_decisions):
                action = reference.decide(runtime.observe())
                actions.append(action)
                if fixed_rate:
                    for target in adapter.macro_controls(action):
                        adapter.step(target)
                        controls.append(target.tolist())
                        endpoints.append(runtime.data.qpos.tolist()+runtime.data.qvel.tolist())
                else:
                    runtime.execute(action)
                row = runtime.physical_sample()
                print(json.dumps(dict(stage=action['memory'], t=row['time_s'], pos=row['screwdriver_pos_m'],
                                      thumb=row['thumb_force_n'], fingers=row['finger_force_n'], support=row['support_force_n'],
                                      tip=row['tip_world_m'], tip_n=row['tip_contact_force_n'], axial=row['tip_axial_force_n'],
                                      cw=-row['rotor_angle_rad']*180/3.141592653589793)), flush=True)
                if action['operation'] == 'finish':
                    break
            else:
                error = 'decision_budget_exhausted'
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        result = evaluator.summary()
        result.update(error=error, controller='calibrated_engineering_reference', perturbation=perturbation or {},
                      control_hz=20 if fixed_rate else '500 Hz smoothed macro controls',
                      initial_height_m=runtime.initial_height_m, initial_rotor_angle_rad=runtime.initial_rotor_angle_rad,
                      model_sha256=hashlib.sha256(screwdriver_scene_xml(perturbation=perturbation).encode()).hexdigest())
        result['source_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in Path(__file__).parent.glob('screwdriver*.py')}
        (folder/'scene.xml').write_text(screwdriver_scene_xml(perturbation=perturbation), encoding='utf8')
        (folder/'result.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
        (folder/'actions.json').write_text(json.dumps(actions, indent=2)+'\n', encoding='utf8')
        if fixed_rate:
            with gzip.open(folder/'controls_endpoints.json.gz', 'wt', encoding='utf8') as stream:
                json.dump(dict(schema=adapter.schema, controls=controls, endpoints=endpoints), stream, separators=(',', ':'))
        runtime.close()
    print(json.dumps(result), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--perturbation', default='{}')
    parser.add_argument('--max-decisions', type=int, default=100)
    parser.add_argument('--fixed20', action='store_true')
    args = parser.parse_args()
    rollout(args.output, json.loads(args.perturbation), args.max_decisions, args.fixed20)
