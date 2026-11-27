# Judge calibration (golden set, model nvidia/nemotron-3.5-lightning-30b-a3b)

30 human-scored pairs. Signed error = judge - human; negative means the judge under-scores.

| Judge | kappa (95% CI) | Spearman (95% CI) | mean signed error | signed error, vocab-mismatch pairs (95% CI) | exact match |
|---|---|---|---|---|---|
| v1 | 0.65 [0.35, 0.84] | 0.68 [0.45, 0.86] | +0.30 | +0.33 [0.08, 0.58] (n=12) | 67% |
| v2 | 0.76 [0.55, 0.86] | 0.76 [0.56, 0.88] | +0.17 | +0.33 [0.08, 0.58] (n=12) | 63% |

kappa(v2) - kappa(v1) = +0.10 [-0.08, 0.37]

Prompt fingerprints: v1=2f06c5b959bf, v2=1016cd4b74c5

## Largest disagreements

**v1**

| query | job | stratum | human | judge |
|---|---|---|---|---|
| q-014 | job-060 | buzzword_trap | 1 | 3 |
| q-003 | job-043 | clear_nonmatch | 1 | 2 |
| q-005 | job-186 | clear_nonmatch | 2 | 3 |
| q-006 | job-037 | seniority_mismatch | 2 | 3 |
| q-009 | job-027 | vocab_mismatch | 2 | 3 |

**v2**

| query | job | stratum | human | judge |
|---|---|---|---|---|
| q-005 | job-186 | clear_nonmatch | 2 | 3 |
| q-006 | job-037 | seniority_mismatch | 2 | 3 |
| q-009 | job-027 | vocab_mismatch | 2 | 3 |
| q-012 | job-058 | buzzword_trap | 1 | 0 |
| q-018 | job-112 | clear_nonmatch | 2 | 1 |
