# Verification — 2026-11-10

Scope: independent algorithm/model copy only. No training, device access or real robot execution. Existing source hashes verified against `source_manifest.json`.

Environment: `/home/mingda/miniconda3/envs/lerobot_rm65/bin/python`; CPU, `torch.set_num_threads(2)`. Pytest is not installed; used the project's unittest runner without installing packages.

| Check | Result |
| --- | --- |
| `python -m unittest discover -s tests -p test_future_dp_mlp.py` | 16 tests passed |
| `python -m unittest discover -s tests -p test_contact_ssl_orientation_model.py` | 14 tests passed |
| `python -m unittest discover -s tests -p test_multimodal_dp_model.py` | 13 tests passed |
| `python -m placement_future_dp_mlp` | exit0; action `[1,16,6]`, last future target1.0666667s; orientation `[1,3]`, release `[1]` |
| Original source SHA-256 | all5 copied/adapted source files unchanged |

Contracts cover: full horizon at5Hz and10Hz visual use, past-only observations, private release MLP/no actor gradients, once-per-observation auxiliary scores over DDIM iterations, masked losses/invalid target isolation, action-stage invariant release scores, native240×320 shear input, orientation conditioning, causal GRU prefix, cache reuse without rerunning ResNet, future time grid, common TCP anchor/rotated-anchor geometry and stage selection safeguards.

Read-only code review: `review_future_dp_mlp` examined model, encoders, training losses, targets and contracts. No critical or important defect found. Reviewer additionally checked cache equivalence, masked NaN gradients, causal tactile-prefix invariance and1,000 random TCP geometry round trips. One minor issue was raised: loss-stage selection alone did not enforce parameter-freeze configuration. Fixed by checking `configure_stage` matches `stage_loss`, documenting the call sequence and adding a failing-then-passing regression test.

These checks establish algorithm interfaces and isolation; they do not establish learned performance,15Hz inference throughput, label quality or hardware readiness. Full data-window adapter, training CLI and real-robot plan execution are not supplied in this model-only change.

## Added generated-action alignment objective — 2026-11-10

The original 16 future-DP contracts remain green. Added 15 tests in `tests/test_future_dp_alignment.py` covering:

- Correct orientation-head regression with an insufficient generated action still yields positive alignment loss and actor gradients.
- Epsilon-to-clean reconstruction at low/high diffusion steps; explicit affine conversion to physical radians.
- Table-normal twist invariance in arbitrary TCP coordinates, exact alignment, and finite gradients at zero/near-pi rotations.
- Masked unknown/NaN labels excluded before arithmetic; target labels receive no alignment gradients.
- Cumulative-alpha weighting, normalization/axis/mask rejection, and direct gradients into actor blocks without release-head gradients.
- Action-stage shared/release freezing; no alignment work in perception/release stages; missing masks produce zero count rather than fake supervision.
- Successful pre-release endpoint selection instead of terminal retreat; no early endpoint forcing when the target is outside the horizon; failed/post-release labels excluded.

Final commands/results:

| Check | Result |
| --- | --- |
| `python -m unittest discover -s tests -p 'test_future_dp*.py'` | 31 tests passed |
| `python -m unittest discover -s tests -p test_contact_ssl_orientation_model.py` | 14 tests passed |
| `python -m unittest discover -s tests -p test_multimodal_dp_model.py` | 13 tests passed |
| `python -m placement_future_dp_mlp` | Passed; unchanged action `[1,16,6]`, orientation `[1,3]`, release `[1]` |
| Python compilation; original source hashes; architecture formula/hash/assets; documentation links | Passed |

Total: 58 tests. Source config enables `alignment_weight=1.0`, but active batch masks require explicit `action_offset/action_scale` and valid physical orientation target/axis. Older batches without masks produce `alignment_count=0`; the data adapter has to supply the new fields for actual training.

Read-only reviewer `review_future_dp_alignment` found no important issues. Additional independent double-precision autograd gradcheck passed with arbitrary targets/normals and nonidentity normalization. A nonzero reference rotation followed by twist about an arbitrary table normal produced effectively zero loss (~8.8e-32), confirming frame composition and yaw invariance. No files were edited by the reviewer.

The new helper is a pure offline label constructor; no recorded data, annotations, sampling programs, robot controls or other policy packages were changed. No actual model training, device access or real-robot execution occurred. Alignment is supervised using a weak successful-TCP reference under a rigid-grasp assumption, not measured object stability; learned performance remains untested.

## Added runnable offline training entry — 2026-11-10

The previously deferred dataset adapter and full trainer are now supplied in this independent package. Real-robot execution remains deferred. Added data_prepare.py, data.py, checkpoint.py, train.py, train_config.json and train_future_dp_mlp.sh. Real source recordings, annotations, old caches and old model packages were not modified; no actual data preparation or formal training was launched.

Training-entry tests use tiny temporary synthetic recordings: full preparation, causal histories, all new physical labels/masks, failed-trajectory action exclusion, train-only normalization, sparse-label sampling/validation, CLI defaults, three one-update stages, five-loss/count logging, strict bundle load, overwrite refusal and resume best-selection restoration. An explicit trial selection regression covers unrelated in-progress recordings without reading them, preserving selected-source identity on cache reuse.

Read-only source inspection passed for the explicit 61 reviewed Oct28 trials:45 successes/16 failures, train43/validation9/test9. Source timestamps were audited without decoding/copying raw packets; alignment windows train240 from15 trials, validation16 from1 trial, test96 from6 trials. Details: `experiments/future_dp_training_checks/20261110/window_audit.json`. Newly appearing Nov10 DRAFT/unfinished recordings are excluded explicitly by `configs/future_dp_recordings_61_20261028.json`, not silently skipped.

Host read-only GPU checks confirmed NVIDIA GeForce RTX4060Ti16GiB, driver595.84, torch2.11.0+cu130, CUDA available in activated lerobot_rm65. Local ResNet18 pretrained weights exist. These checks do not benchmark native-resolution GPU training, memory use or convergence.

Read-only reviewer review_future_dp_training_entry verified the training entry and independently resumed a six-update synthetic experiment with bit-identical final tensors. Review found a best-artifact alias consistency issue on checkpoint rollback. Fixed with immutable versioned best checkpoint/bundle pairs and strict identity/step/model validation before aliases are restored; regression passed. Export now records train-only normalization provenance in training_metadata.normalization. Focused re-review found no important issues.

Latest verification commands and outcomes are recorded after the final run below. Synthetic tests do not establish learned placement quality; no trained new-model bundle has been created from the61 real demonstrations.

| Final check | Result |
| --- | --- |
| `python -m unittest discover -s tests -p 'test_future_dp*.py'` | 36 tests passed, including5 training-entry tests |
| `python -m unittest discover -s tests -p test_contact_ssl_orientation_model.py` | 14 tests passed |
| `python -m unittest discover -s tests -p test_multimodal_dp_model.py` | 13 tests passed |
| `bash -n train_future_dp_mlp.sh`; package compileall; launcher `--help` | Passed |
| Launcher `--source recordings --trials-file configs/future_dp_recordings_61_20261028.json --inspect-only` | Passed:61 reviewed trials,43/9/9 splits |
| Original copied/adapted source hashes | 5/5 unchanged |
| Real new cache/output destinations | Neither exists; formal training not started |

Total63 tests passed. Final selection review found a misplaced assertion in the new test; moved it back into the CLI test and reran all36 new-package tests successfully. No remaining important reviewer findings.

## Added deployment entry — 2026-11-10

User-trained `outputs/future_dp_mlp_61_alignment_v1/final_bundle.pt` now exists, with recorded stages2000/6000/2000 and10000 total updates. Strict CPU loading and both CPU/CUDA hardware-free launcher preflight passed. Trained parameters and model structure were not modified.

New runtime/client/bridge/launcher adapt only this model's identity and snapshot API. Shared native history, frame caches, cancellable worker, measured-anchor interpolation and command-aware controller remain reused. Package exports are lazy so the touchsensor hardware process does not import torch. Preview reuses SDK shear and the existing orientation/probability renderer. Full operation and command details: `DEPLOYMENT.md`.

| Fresh verification | Result |
| --- | --- |
| `python -m unittest discover -s tests -p 'test_future_dp*.py'` | 43 passed, including7 new deployment contracts |
| `python -m unittest discover -s tests -p 'test_multimodal_dp*.py'` | 135 passed |
| `test_deploy_environment.py` | 4 passed |
| `test_contact_ssl_orientation_preview.py` | 11 passed |
| New launcher bash syntax; package compileall | Passed |
| Real trained bundle `--device cpu --check-only` | Passed; model_type=future_dp_mlp, H16, vision5, tactile50, action/plan15, send30 |
| Real trained bundle `--device cuda --check-only` | Passed on host; no device bridge started |
| Explicit `--simulate --demo-model --headless --device cpu --max-predictions 3` | Passed;3 complete16-target shadow predictions, orientation vectors and no physical devices |
| Original copied/adapted source hashes | 5/5 unchanged |

Total193 tests passed. Simulation created no physical motion: `simulation=True`, `motion-capable=False`, predictions `executing=False`. Initial sandbox socket bind was prohibited; explicit synthetic-only local socket run succeeded outside the sandbox. Synthetic model latency is not a trained-model hardware throughput benchmark.

Read-only reviewer `review_future_dp_deployment` independently ran all7 new deployment tests and found no blocking/important correctness issue. It verified common-anchor decoding, preserved timestamps, SO(3) interpolation, once-per-observation scoring, preparation/stop cancellation and torch-free hardware imports. Minor suggestion to include explicit model_type in policy metadata was applied.

These results establish offline integration and trained-checkpoint compatibility, not real-world placement success or sustained15Hz replanning. No physical camera, tactile SDK, AG95 or RealMan session was started for verification, and no robot command was sent.

## 200ms CNN endpoint-difference gating — 2026-11-11

Implemented the user-approved endpoint difference instead of the previously discussed mean/absolute-mean/peak aggregation. New training configuration enables `temporal_gating=true`, `difference_window_s=0.2`, `normalize_modality_features=true`. Existing trained bundles retain legacy behavior. No real-data training, sensor connection or robot execution was started.

Added 19 CPU contracts in `tests/test_future_dp_temporal_gating.py`. Initial tests failed before implementation because the module/configuration did not exist. Tests then exposed a floating timestamp subtraction boundary issue; one-ULP endpoint correction fixed it, with float32/float64 coverage. Final focused run: 19 passed.

Full regression ran unittest discovery for `test_future_dp_*.py` plus the function-style `test_*` contracts in those modules using `unittest.FunctionTestCase`: **83 tests, zero failures/errors/skips**. This includes tiny temporary synthetic training-entry checks, not a formal training job. Coverage includes irregular-time endpoint selection and gradients, insufficient history flags, missing touch, constant content, independence from temporal embeddings, actor gradients/stage freezes, unchanged auxiliary scores, one context/gate evaluation per DDIM plan, pre-weight feature scales, strict new/old bundle schemas and cached/direct encoding parity.

Loaded the actual historical bundle `outputs/future_dp_mlp_61_alignment_v1/final_bundle.pt` before and after source changes. For identical synthetic encoded observations and a fixed CPU noise generator, all returned prediction tensors match **bit-for-bit**, and state-dict keys match exactly. This is a checkpoint compatibility check, not a placement-quality test.

Native-size random CPU smoke used the formal 128-dimensional, four-layer, ten-DDIM-step configuration: RGB `[1,4,3,128,128]`, native shear `[1,32,2,2,240,320]`, paired CNN features `[1,32,256]`. It produced finite actions `[1,16,6]`, weights `[4,1,16,2,128]`, and the expected 526-dimensional gate input. A second observation with the same source timestamps encoded zero new RGB/tactile frames while updating temporal positioning. New inference throughput and task performance have not been measured on a trained dynamic-gate model.

Independent read-only review `review_endpoint_gate` found no correctness/regression issue and independently passed all 19 focused tests. Applied its minor wording clarification: visual content is before **temporal** encoding but retains fixed spatial positions. The working directory has no valid Git repository, so changes remain in the requested workspace without a commit or branch operation.

## Tactile-only gate and explicit action difference token — 2026-11-11

New-training configuration now enables `tactile_only_gating=true` and
`tactile_difference_token=true`, in addition to the previous temporal/normalization
settings. The gate receives only GRU128 + projected CNN difference128 + contact
logit1. The shared 200ms difference projection is also appended to actor tactile
memory; visual/history tokens and auxiliary heads remain unchanged.

The new suite initially failed all 16 contracts on the missing configuration,
before production edits. After implementation those 16 passed, and an additional
parameterized contract covers all four independent switch combinations with
zero, insufficient and sufficient tactile history. Final complete future-DP
regression: **100 tests, zero failures/errors/skips**, including unittest cases
and function-style contracts. Temporary tiny synthetic training-entry tests are
part of that suite; no formal training was launched.

Verified direct actor access by fixing every gate to equal weights: changing
only the CNN endpoint difference changes predicted action noise while contact,
orientation and release scores remain identical. Action gradients reach the
selected CNN endpoints and shared projection. Other checks cover exact 257D
contents, exclusion of vision/state/timing from the gate, once-per-plan reuse,
per-sample invalid-difference masking, valid zero differences, preserved null
behavior, cached/direct parity, auxiliary isolation and stage freezing.

Historical migration and behavior checks passed for pre-temporal and 526D
models: fixed-input/fixed-noise predictions match pre-change references exactly.
The actual `outputs/future_dp_mlp_61_alignment_v1/final_bundle.pt` was also checked
against the saved pre-change model source: all ten returned tensors match
bit-for-bit and state-dict keys are identical. Incomplete new-field schemas and
old weights relabeled as the new gate are rejected.

Native-size CPU inference used RGB `[1,4,3,128,128]`, shear
`[1,32,2,2,240,320]`, d128, four layers and ten DDIM steps. It produced finite
actions `[1,16,6]`, gate weights `[4,1,16,2,128]`, visual memory `[1,64,128]`,
tactile memory `[1,34,128]` (32 GRU + 1 difference + 1 masked null), and a 257D
gate input. Repeated source timestamps encoded zero new RGB/tactile frames.

Independent read-only review `review_tactile_gate_memory` found no Critical or
Important issues and independently passed the initial 16 tests plus all 12
switch/history combinations with finite forward/backward checks. Its optional
single-switch coverage suggestion is included in the final 100-test regression.
References and logs are under
`/tmp/future_dp_tactile_gate_before_20261111_182326/`; these are temporary evidence,
not collected recordings or trained models. No sensors or robot were started.
New learned task performance and real-time throughput require retraining and
subsequent measurement; this verification establishes algorithm integration.

## Dedicated perception-to-joint training entry — 2026-11-11

Added `train_future_dp_mlp_two_stage.sh` and `train_two_stage_config.json` for the
approved two-stage schedule: perception3000 at1e-4, then joint10000 at1e-4.
The shared trainer now accepts `[perception,joint]` and mutually exclusive
`--two-stage-steps P J`, while original three-stage defaults and joint-only
training remain supported. The dedicated launcher selects the reviewed61 trial
list, existing cache, current257D/difference-token model config and an independent
`outputs/future_dp_mlp_tactile_change_two_stage_v1` output.

New contract suite initially reported six missing-feature failures and one
existing validation pass. After implementation all seven new tests pass. They
cover schedule validation, CLI override/exclusion, external-directory launch,
actual two-stage updates with every named parameter trainable in stage2, all
five valid objective counts, exact stage exports, strict new-model bundle
loading, and interrupted-joint resume with bitwise-identical final parameters
relative to uninterrupted training.

Final future-DP regression: **107 tests, zero failures/errors/skips**, including
function-style contracts and the existing three-stage training/export tests.
Shell syntax checks passed. The new launcher `--device cpu --inspect-only`
reported61 reviewed records,45 successes/16 failures and43/9/9 train/validation/test
splits without preparing data or starting training. Original three-stage
launcher/config bytes match the backup. No formal two-stage output was created.

Independent read-only reviewer `review_future_two_stage` found no Critical or
Important issues and independently passed all seven tests, including full
stage2 unfreezing and resumed parameter equality. Verification used temporary
synthetic recordings/updates on CPU only; no real-data training, GPU benchmark
or hardware access occurred. Baseline/logs are temporarily stored at
`/tmp/future_dp_two_stage_before_20261111_194111/`.
