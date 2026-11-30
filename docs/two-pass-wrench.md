# Two-pass wrench

Task ID: `two_pass_wrench`. The hand holds a free adjustable wrench, turns a
passive nut, withdraws, re-engages and completes a second turn. Exact gates are
implemented by [two_pass_wrench_evaluate.py](../dexhand_agent/two_pass_wrench_evaluate.py).

```sh
.venv/Scripts/python.exe -m dexhand_agent.migration_collection --task two_pass_wrench --output runs/two_pass_wrench_demo --video
.venv/Scripts/python.exe tools/check_migration.py runs/two_pass_wrench_demo
```

The derived visual mesh comes from the YCB Google adjustable-wrench scan and
retains CC BY 4.0 attribution. See [provenance](../assets/two_pass_wrench/provenance.json)
and [third-party notices](../THIRD_PARTY_NOTICES.md).
