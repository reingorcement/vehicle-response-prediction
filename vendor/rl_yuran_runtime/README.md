# rl_yuran runtime source snapshot

This snapshot is copied from the user's local `rl_yuran/pycarsimlib` control project
for the requested Python + CarSim integration. `SOURCE_MANIFEST.json` records every
included Python, YAML and CSV file and its SHA-256. It contains no CarSim DLL,
license, database, training samples or learned SAC checkpoint.

The stability controller uses the original MLP policy/value networks, replay
buffer and vehicle input/output labels. Historical control environments remain
available for regression tests. Their hardcoded paths/defaults are not the
configuration for `stability_control`; use `configs/stability_server.yaml`.

Local compatibility fixes are described by `local_patches/rl_yuran.patch` and its
manifest at the repository root. The preview heading bug is corrected in this
snapshot and in the local source. No new license is assigned to the supplied
project; original ownership remains unchanged.
