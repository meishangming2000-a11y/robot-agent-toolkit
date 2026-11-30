# YCB044 screwdriver rebuild recipe

The builder converts the official YCB044 Google16k archive into native geometry,
collision parts and a portable `cache/profile.json`. It performs no download,
simulation, mesh repair, rescaling or physical calibration.

Obtain the [pinned official archive](https://ycb-benchmarks.s3.amazonaws.com/data/google/044_flat_screwdriver_google_16k.tgz).
It must be 5,147,902 bytes with SHA256
`145589358015d641b1b0998dd8685dc01ed1b6a40535dd18f2063df84f69af91`.

```sh
.venv/Scripts/python.exe -m pip install ".[scans]"
.venv/Scripts/python.exe -B tools/build_scanned_screwdriver.py --archive inputs/044_flat_screwdriver_google_16k.tgz --output build/ycb044_rebuild_001
```

Use a new output directory. The [recipe JSON](scanned_screwdriver_recipe_v1.json)
pins dependencies, native hashes, ordered collision-part hashes and roles,
CoACD settings and a portable reference profile. The builder preserves fresh
measurements in `recomputed_profile.json`. `comparison.json` checks ordered
hashes, roles and nonnumeric metadata; numeric binding uses the exact `.12g`
serialization used by the runtime's XML writer. A mismatch fails while retaining
the new output for inspection.

Mass is 0.0984 kg. COM and inertia assume a uniform solid; friction and the
engineered fixture are uncalibrated assumptions. The original YCB dataset
retains CC BY 4.0 attribution; see [third-party notices](../THIRD_PARTY_NOTICES.md).
Use the profile with the [prepared-asset workflow](../docs/scanned-tool-data.md#prepared-assets-and-one-demonstration).
