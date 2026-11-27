# Golden/dev split adjustment

The four-level requirement (every score 0-3 present in the golden set) was not met by the
original blind split: both pairs scored 0 landed in dev. Pair p20 (dev, scored 0) and
pair p19 (golden, scored 2) were swapped; both are
`clear_nonmatch`, so stratum counts (and the 30/10 sizes) are unchanged.
The swap was made after seeing human labels, so it is disclosed here. The original key is kept in
`data/golden_key.before_swap.json`.
