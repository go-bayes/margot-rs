# margotrs 0.4.1

* Updated `margot_rs_library()` iterative GLM controls (`logistic` and `proportional_odds`, including binary-outcome presets) to `tolerance = 1e-6` and `max_iterations = 400L`, leaving closed-form continuous `ridge` unchanged (`penalty = 1e-4`, `tolerance = 1e-12`, `max_iterations = 150L`).
* Updated exposure and observation presets to default to a three-tier standardised penalty ladder `c(0.01, 0.1, 1.0)` (resolving `glm_penalty = NULL` to `1e-2` and appending any strictly stronger tiers from `c(0.1, 1.0)` above an explicit `glm_penalty`), preventing high-dimensional L-BFGS convergence stalls.
* Paired with `margot-rs 0.4.1`, which adds active-class fitting for sparse categorical exposure folds (`>= 2` active classes), `Failure::LineSearchStalled`, and `2..=16` `inner_folds` planner validation while preserving fail-closed zero-mass checks for policy-demanded destinations.

# margotrs 0.4.0

* Added schema-v2 single-arm estimation (`policy = ...` on `margot_rs_prepare_multi_wave_input()` and `margot_rs_prepare_multi_wave_batch_input()`), one-occasion (`T = 1`) censoring-only reconstruction, retained held-out `stage_predictions` (`margot_rs_read_stage_predictions()`), and two-object single-arm `margot_rs_contrast()` / `margot_rs_as_lmtp()`.
* Added ORCID metadata and documentation site links.
