# Practical control resource envelope

The canonical active control table at the central model (`theta=.35`, `kappa=.02`, `T=300`, `Qmax=5`, 641 uniform belief points, 161 Gauss-Hermite nodes, `mode=active`) was built in a fresh Python process on a 16 GiB Apple Silicon Mac. The measured peak process resident set size (`wait4`/`ru_maxrss`) was **3,628,892,160 bytes (3.380 GiB)**. Solving took 17.99 s; solve plus atomic serialization took 19.09 s. The saved table occupied **611,250,986 logical bytes (582.93 MiB)**, with 46,148,150 sparse transition nonzeros (554.7 MiB of transition storage).

For full uniform-grid campaigns, a dedicated machine with 16 GiB RAM and 30 GiB free disk is a conservative working budget when serializing heavy control jobs (29 cached artifacts totaled ~12.54 GiB on disk). Regenerable control caches are excluded from version control.

Repeat the cold table profile from the repository root with a new output path:

```sh
python verification/profile_resources.py \
  --artifact outputs/control_cache/profile_cold \
  --output outputs/reproduction/resource_envelope.json
```

The practical numerical refinement check can be repeated with:

```sh
python verification/verify_control.py --practical \
  --output outputs/reproduction/practical_refinement.json
python verification/verify_control.py --practical-extra \
  --output outputs/reproduction/practical_refinement.json
```

Summary refinement metrics across all 18 model/mode families are recorded in [all_refinement_steps.csv](../outputs/tables/all_refinement_steps.csv).
