# Checking a local run

Install the pinned test dependencies and public robot assets as described in
[Contributing](../CONTRIBUTING.md). Run `python -m pytest tests -q`.

Use `python tools/check_migration.py EPISODE` for migration episodes and
`python tools/check_learning_data.py --episode EPISODE --output REPORT.json`
for synchronized reference data. The checkers bind source and asset hashes,
validate records and perform fresh physical replay. Preserve rejected and
failed episodes; task acceptance and data integrity are separate checks.

Rendering requires working OpenGL. CI includes a [headless software rendering route](https://mujoco.readthedocs.io/en/stable/programming/rendering.html).
