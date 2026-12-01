# Contributing

For a first look at the project, follow the [demo walkthrough](docs/getting-started.md).
The [documentation index](docs/index.md) links task, data and agent guides.

Use Python 3.12, install the project, and fetch the pinned public robot assets:

```sh
python -m pip install -c requirements-tested.txt -e ".[video,test,scans]"
python tools/fetch_assets.py
python -m pytest tests -q
```

Rendering requires working OpenGL. The CI also exercises a headless software
renderer. Run a reference demo with `python quickstart.py --task wrench_turn`.

Keep task and quality criteria independent from policies. New task changes
should include their scene, action mapping and evaluator tests. Retain failed
episodes and source hashes. Engineering references and online agent actions
must be identified in saved data. Do not commit downloaded assets, scan caches,
environments, credentials or bulk run output.
