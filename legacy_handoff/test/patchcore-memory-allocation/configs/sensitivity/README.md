# Sensitivity configurations

Each file is `../mvtec_pilot_v2.json` with **one** field changed, so differences can be attributed to that field. Run them on the same caches and seeds as v2, after the pilot and before the protocol is frozen. Selection may use these runs; decisions taken from them must be recorded in `docs/method_spec.md` and `docs/experiment_protocol.md`. Do not choose among them by test metrics without labeling the result exploratory.

| File | Changed field | Question |
|---|---|---|
| `alpha_0.25.json`, `alpha_0.75.json` | `reconstruction_weight` | How sensitive is the joint choice to α (0.5 is the full-space distance)? |
| `sampler_random.json` | `sampler` | Does coreset versus random sampling change the selected D? |
| `whitening_eps_0.001.json`, `whitening_eps_0.1.json` | `whitening_regularization` | Is `whitened_joint` stable to ε? |
| `calibration_cap_16384.json` | `max_calibration_patches` | Is the calibration loss estimate stable to the patch cap? |
| `fit_cap_16384.json` | `max_fit_patches` | Is PCA (and the variance-only D) stable to the fit sample size? |
| `raw_in_joint.json` | `include_raw_in_joint` | Does adding the raw D = P candidate change the joint choice? |

The original `../mvtec_pilot.json` (pool 2048) is itself the "pool cap" comparison: rerun it to show how many cells were pool-bound.

```bash
for f in configs/sensitivity/*.json; do
  python -m patchcore_budget run --cache artifacts/cache/bottle --config "$f" --out "results/bottle_sens_$(basename "$f" .json)_seed0"
  python -m patchcore_budget audit --run "results/bottle_sens_$(basename "$f" .json)_seed0"
done
```
