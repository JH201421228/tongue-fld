# Exact participant partitions without source identifiers

The study used the MFF-TDF release at [ab9806b](https://github.com/MLDMXM2017/MFF-TDF/tree/ab9806bfa951034a65748e250a7393eaf5349513). The CSV in this directory is an assignment schedule, not a list of people. It contains no image names, source identifiers, individual outcome sequence, measurements or predictions. Applying it to source records requires separate access to the release. Keep any linked outputs private.

## How to read assignments.csv

All indices start at zero. There are 120 rows, two outcome strata for each of ten outer and fifty inner partitions. Sort the original CSV by quesid as text in ascending order. Stratum 0 corresponds to FLD _0 and stratum 1 to FLD _1. The first letter F preserves leading zeros when read in spreadsheet software. Each following digit is one fold number. The n field counts digits.

1. For each repeat, take the rows with outer_test equal to -1. Read one digit for each record within its stratum in sorted order. The digit gives its held-out fold (0 to 4).
2. For each outer fold f, remove its held-out records. Retain the same relative order for the other records. Within each stratum read the stream with outer_test equal to f. Each digit gives the inner validation fold (0 to 2). The removed records receive -1 in the full inner array.
3. Use all ten repetitions for tabular and file experiments and the first three for the neural comparisons. These are repeated observations of the same cohort.
4. The contiguous sensitivity analysis instead uses five nearly equal consecutive blocks of the sorted rows. For each block, exclude it and divide the remaining rows in order into three blocks using numpy.array_split. Permutations generate fresh partitions as specified by study/controls.py.

## Verification

Run from the package root with Python and NumPy installed.

```sh
python study/fold_schedule.py
python study/fold_schedule.py --csv private/Physiological_Indicators_and_Labels.csv
```

The first command checks schema, lengths, coverage and stratification. The second checks the source file and reconstructs both assignment arrays. It verifies SHA-256 against reports/cohort-audit.json using C-order signed 8-bit values. The shapes are (10, 5717) and (10, 5, 5717). Optional argument --output private/verified-folds.npz stores only these arrays and will not overwrite files. The complete training input with IDs, outcomes and duplicate groups is created separately by study/prepare.py.

The outer seed is 2026120801 + 100 times the repetition. The inner seed is the outer seed plus 1 plus the outer fold. The audited cohort contained no duplicate groups. The generation code uses scikit-learn 1.7.2. The schedule can be decoded independently of the splitting library.
