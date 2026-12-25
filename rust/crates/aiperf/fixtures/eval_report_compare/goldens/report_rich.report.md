# Eval report

- schema: `aiperf.eval.report/2`
- aiperf: `0.16.0-dev.0`

## Caveats

- contamination: training-data contamination of the model under test is not ruled out by this tool; treat absolute scores with care
- relative evidence: scores are relative A/B evidence under the recorded task and agent policy, not leaderboard-comparable results
- fidelity: verification is fresh_verify (a new container plus git apply --index, stronger isolation than Harbor's default SHARED verifier topology); whole-run/leaderboard comparability is not claimed
- usage: records preserve absent usage as unknown; trajectory usage counters are known-only/incomplete
- billing: crash billing is incomplete; unjournaled or unpublished calls may be missing; no dollar cost
- timing: client plane at run concurrency; co-tenancy unmeasured; no runner-overhead claim
- environment: phase networks and unenforced requests unrecorded; absence does not establish enforcement
- verifier Compose cache: observation not recorded; absence does not establish cache eligibility or Harbor equivalence
- runtime: backend, budget policy and startup profile/identity unrecorded; absence is unknown

## Endpoint profile `bf16`

**2 passed / 6 eligible, 1 excluded, 1 unscored, 1 infrastructure-failed, 0 harness-faulted** — complete: false

- eligibility source: `eligibility.json`
- pass@1: 0.5000 ± 0.2887 (3 tasks)
- pass@2: 0.6667 (3 tasks); pass^2: 0.4167
- format errors: 2/45 model calls (0.0444)
- limit stops: 1/9 repetitions (0.1111)
- limit stops by kind: `model_calls` 1

| repository | tasks | passed | pass@1 |
| --- | ---: | ---: | ---: |
| django\_\_django | 2 | 2 | 0.7500 |
| sympy\_\_sympy | 1 | 0 | 0.0000 |

Stop reasons:
- cancelled: 1
- limit: 1
- sandbox_lost: 1
- submitted: 6

Turns to submit (model calls):
- 3: 1
- 5: 2
- 7: 1
- 9: 2

Excluded tasks:
- `pallets__flask-3001`: cancelled

Unscored tasks:
- `scikit-learn__scikit-learn-14710`: verifier_not_applicable

Infrastructure-failed tasks:
- `astropy__astropy-8872`: container_lost

Ineligible tasks:
- `astropy__astropy-7606`: oracle_failed
