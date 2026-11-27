# Judge calibration (dev set, model nvidia/nemotron-3.5-lightning-30b-a3b)

10 human-scored pairs. Signed error = judge - human; negative means the judge under-scores.

| Judge | kappa (95% CI) | Spearman (95% CI) | mean signed error | signed error, vocab-mismatch pairs (95% CI) | exact match |
|---|---|---|---|---|---|
| v1 | 0.90 [0.00, 1.00] | 0.81 [0.41, 1.00] | +0.20 | +0.00 [0.00, 0.00] (n=4) | 80% |
| v2 | 0.86 [0.00, 1.00] | 0.80 [0.41, 1.00] | +0.10 | +0.00 [0.00, 0.00] (n=4) | 70% |

kappa(v2) - kappa(v1) = -0.04 [-0.16, 0.07]

Prompt fingerprints: v1=2f06c5b959bf, v2=1016cd4b74c5

## Largest disagreements

**v1**

| query | job | stratum | human | judge |
|---|---|---|---|---|
| q-007 | job-023 | clear_match | 2 | 3 |
| q-040 | job-157 | seniority_mismatch | 2 | 3 |
| q-005 | job-004 | vocab_mismatch | 3 | 3 |
| q-011 | job-059 | buzzword_trap | 1 | 1 |
| q-020 | job-193 | clear_nonmatch | 2 | 2 |

**v2**

| query | job | stratum | human | judge |
|---|---|---|---|---|
| q-007 | job-023 | clear_match | 2 | 3 |
| q-020 | job-193 | clear_nonmatch | 2 | 1 |
| q-040 | job-157 | seniority_mismatch | 2 | 3 |
| q-005 | job-004 | vocab_mismatch | 3 | 3 |
| q-011 | job-059 | buzzword_trap | 1 | 1 |
