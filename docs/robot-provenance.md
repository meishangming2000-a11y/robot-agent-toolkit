# Robot models and composition

The Panda arm and Shadow Hand come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
at revision `370c43965323c0944b433b202aac5058b5f907a9`.
[The asset manifest](../assets/manifest.json) pins URLs, sizes and SHA256 hashes.
Run `python tools/fetch_assets.py` to download them into ignored `assets/vendor`.

[scene.py](../dexhand_agent/scene.py) mounts the Shadow wrist/hand subtree on
Panda's attachment and merges its actuators, tendons and contact definitions.
It adds task fixtures, a mount, cameras and named-joint initialization in memory.
Downloaded source robot descriptions and meshes remain unchanged.

Both upstream descriptions retain Apache-2.0 licensing and attribution.
[Third-party notices](../THIRD_PARTY_NOTICES.md) include the upstream links and
local license copies. The combined simulation is an engineering demo.
