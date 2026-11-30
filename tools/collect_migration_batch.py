"""Run the bounded private migration batch collector from a source checkout."""

from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dexhand_agent.migration_batch import main


if __name__ == '__main__':
    raise SystemExit(main())
