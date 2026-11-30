"""Check recorded VLA integrity and split/expert eligibility without a GPU."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dexhand_agent.vla_data import load_episode_manifest, validate_episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", type=Path)
    parser.add_argument("--require-expert", action="store_true",
                        help="Fail if any episode is not a qualified engineering expert")
    parser.add_argument("--split", choices=("development", "train", "validation", "final"),
                        help="Fail if any episode has a different recorded split")
    args = parser.parse_args(argv)
    results, passed = [], True
    for path in args.episodes:
        result = validate_episode(path)
        result["episode"] = str(path.resolve())
        result["eligible"] = result["valid"] and (not args.require_expert or result["expert_qualified"])
        if result["valid"]:
            manifest = load_episode_manifest(path)
            result["task"] = manifest["provenance"]["task"]
            result["split"] = manifest["provenance"]["split"]
            if args.split and result["split"] != args.split:
                result["eligible"] = False
                result["errors"].append(f"expected {args.split} split, got {result['split']}")
        passed = passed and result["eligible"]
        results.append(result)
    print(json.dumps({"passed": passed, "episodes": results}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
