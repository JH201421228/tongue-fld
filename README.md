# Tongue imaging and ultrasound-defined fatty liver

Reproducibility package for the internal validation study of 5,717 adults. The primary comparison adds 332 tongue-image descriptors to routine measurements in the same tree learner, partitions and tuning budget. Original, greyscale and channel-equalised images have separate refits. The supplementary analyses address file attributes, release order, neural fusion and logistic recalibration.

**Scope.** The clinical-only, image-only and fusion networks use the same 15 outer splits and three seeds. Each network contributes 135 inner fits and 45 refits. Comparisons estimate the incremental value of each input in one cohort. Published results from the source investigators are contextual.

## Where to start

- See [model performance](reports/article/performance-by-panel.csv), [paired comparisons](reports/article/paired-contrasts.csv) and [matched neural comparisons](reports/article/matched-neural-contrasts.csv) for the main results.
- See [colour contrasts](reports/review/colour-intervals.csv) and [recalibration results](reports/review/calibration-summary.csv) for the sensitivity analyses.
- To reproduce the splits, start with the [assignment format and verification procedure](reports/splits/README.md).

The protocol files document earlier plans. For the analyses reported in the manuscript, follow the commands below. The [image and fusion models](study/restored.py) use ConvNeXt-Tiny with 384 × 384 inputs and select epochs by inner validation AUROC. The [clinical network](study/review_clinical.py) uses the same outer splits and seeds.

## Check the package without the source data

Use a clean Python 3.11 environment. Run commands at the repository root. Do not disable Python assertions.

```sh
python -m pip install -r requirements/report.txt
python study/fold_schedule.py
python -m unittest discover -s tests
```

The fold check needs only NumPy. It validates the class counts, all 120 assignment streams and their structure. The tests also check the colour contrasts and calibration summaries. SHA256SUMS lists archive file digests. Check it before regenerating reports. A fresh working copy is recommended because research scripts regenerate files under reports/.

## Recover the original partitions

Obtain the [MFF-TDF release](https://github.com/MLDMXM2017/MFF-TDF/tree/ab9806bfa951034a65748e250a7393eaf5349513) from the source investigators. Cite [Gao et al.](https://doi.org/10.1016/j.jare.2025.10.003) and follow the source terms. Place the original CSV and extracted JPEG folder under private/. Leave filenames and row values unchanged.

```sh
python study/fold_schedule.py --csv private/Physiological_Indicators_and_Labels.csv
python study/prepare.py --csv private/Physiological_Indicators_and_Labels.csv --images private/Tongue_Images --output private/cohort
```

The [published assignment schedule](reports/splits/README.md) reconstructs the exact outer and inner arrays from the CSV. The second command independently regenerates the training cohort after checking images and duplicate groups. Compare private/cohort/audit.json with reports/cohort-audit.json, especially the outer and inner SHA-256 values. Raw file hashes can vary with CSV line endings. The normalised CSV hash must agree.

## Fit the tabular models and controls

Use the reporting environment. Run in the order shown. The first command fits 50 outer training sets. The original controls create the feature cache and the fixed-tree comparisons needed by the follow-up scripts.

```sh
python study/fit_primary.py --csv private/Physiological_Indicators_and_Labels.csv --images private/Tongue_Images
python study/report_primary.py --output runs/primary-summary
python study/tabular_summary.py
python study/controls.py
python study/review_controls.py colour
python study/review_controls.py blocked
python study/review_files.py
python study/review_ledger.py
python study/review_colour_inference.py
python study/review_colour_plot.py
python study/review_order_plot.py
python study/paper_explain.py
```

The colour analysis uses the same 2,000 participant draws across models and repetitions. Intervals condition on the fitted predictions. The brightness test uses only the first repetition. File attributes are evaluated separately. Release identifiers define blocks, with no assumption that they record acquisition time. The 10 permutations each generate new stratified partitions and refit both trees.

## Fit the neural models

Use isolated environments. The image-only and fusion models used B200 GPUs. The clinical network used a CPU. Different CUDA, GPU and library versions may affect results. The snippets below use a POSIX shell from the checkout root. Keep inputs and run outputs in the same private directory structure across environments.

For three-seed fusion use Python 3.12 and requirements/restored.txt. Obtain the [pinned timm checkpoint](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k/resolve/aa096f03029c7f0ec052013f64c819b34f8ad790/model.safetensors) as private/restore-v3/model.safetensors. The loader verifies its hash. Run the cache builder once before starting workers.

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python study/restored_inputs.py
for r in 0 1 2; do
  for f in 0 1 2 3 4; do
    for seed in first second third; do
      python study/restored.py "$seed" "$r" "$f" || exit 1
    done
  done
done
```

For the follow-up image-only arm, repeat that loop with --image-only appended to the Python call before the shell error check. Outputs are separated under runs/restored and runs/matched-image. Each seed has three inner fits and one refit per outer split. Inner fits run 50–100 epochs with patience 15. The median selected epoch determines refit duration. The clinical-only arm uses requirements/review-cpu.txt and `python study/review_clinical.py`. Do not run two workers on the same unit.

## Rebuild the comparisons

Return to the reporting environment with all completed private outputs. Use all 45 seed-by-split units for each of the three neural models. The three comparisons in matched-neural-contrasts.csv use paired participant resampling and are descriptive. They are separate from the eight Holm-adjusted tests.

```sh
python study/restored_ledger.py
python study/article_metrics.py
python study/review_stats.py
python study/review_calibration_evidence.py
python study/review_calibration_plot.py
python study/review_ledger.py
```

The article script writes fold results, operating points, calibration diagnostics, paired AUROC contrasts and referral differences under runs/manuscript/. The neural models use only repetitions 1–3. AUROCs are computed after pooling held-out predictions within each repetition, then averaged. The calibration audit uses saved inner predictions and tests agreement with the separate logistic fitting implementation. The held-out labels do not estimate the recalibration mapping.

## Matched greyscale fusion and recalibration audit

After running the RGB fusion and clinical-only networks, repeat the same Linux
training loop with `study/grey_fusion.py` in place of `study/restored.py`.
The verified 480-pixel RGB cache is converted to 8-bit luminance using the
OpenCV RGB-to-grey convention. The single channel is replicated three times
before the original transformations and normalisation. Geometry, clinical
inputs, weights at initialisation, seeds, splits and selection rules are unchanged.
Keep all 45 seed-by-split directories in `runs/grey-fusion` and retain the
original RGB outputs. In the reporting environment run:

```sh
python study/restored_ledger.py --grey
python study/grey_comparison.py
python study/grey_audit.py
python study/grey_brier_check.py
python study/audit_table8.py
```

The comparison requires all 180 fits. It uses the same 2,000 resampled
participant sets across models and repetitions. The independent audit rebuilds
the predictions from the saved test views and checks the AUROC intervals by
ranking the resampled observations directly. The recalibration audit checks
the fold-specific slopes and ranks for fusion and the ensemble against the
original held-out probabilities. It requires the outputs of the calibration
commands above.

## Public outputs and boundaries

- `reports/grey-fusion/brier-crosscheck.csv` reports exploratory paired Brier differences (first minus second, lower favours the first model). For each of the same 2,000 participant draws, the weighted calculation is checked by direct resampling. The intervals are conditional and unadjusted for multiple comparisons.
- `reports/grey-fusion/matched-repetitions.csv` gives the AUROC and Brier score for each model in each of three repetitions. `paired-auroc.csv` gives mean AUROCs and paired differences with 95% percentile intervals conditional on the fitted predictions. The greyscale analysis comprises 135 inner fits and 45 refits. It is exploratory and does not identify the source of colour differences.
- reports/extension/repeat-metrics.csv contains the first-partition brightness analysis and label permutations. The repeated colour refits are in reports/review/colour-paired.csv and colour-intervals.csv.
- reports/article contains the recalculated performance tables. reports/restored contains aggregate fusion training and evaluation records. reports/review includes file controls, calibration and both single-input neural summaries.
- Model logs, source IDs, linked assignments, individual outcomes, probabilities, photographs, pretrained parameters and trained weights are excluded from this distribution. Aggregate learning curves are included. Obtain any third-party inputs separately under their applicable terms.
- Training-only historical protocols explain versioned methods. Follow this README for execution. The package does not include private server automation or access credentials. It makes no claim of external validation or clinical deployment readiness.

## Calibration uncertainty and neural training costs

Run these commands from the repository root in the reporting environment.

* Run `python study/neural_cost.py` with the public epoch logs to reproduce [neural-training-cost.csv](reports/review/neural-training-cost.csv). The calculation counts trainable scalars in one network, including affine normalisation and layer scale. It excludes the optimiser and moving-average copies. After training, add `--check-private` to compare against all 180 final state dictionaries and 720 original fit logs.
* After generating primary and recalibrated out-of-fold probabilities, run `python study/joint_calibration.py` to reproduce [joint-calibration-intervals.csv](reports/review/joint-calibration-intervals.csv). This requires local predictions and the cohort file. Aggregate checks and timing reconstruction do not require participant data.

The calibration intercept and slope are estimated jointly. For each of 2,000 draws (NumPy default_rng seed 20261208), the same participant indices are used across six rows and three repetitions. The evaluation regressions are re-estimated in each repetition, their coefficients are averaged across repetitions, and the 2.5th and 97.5th percentiles give pointwise conditional intervals. Predictive models and fold-specific recalibration functions remain fixed. The intervals exclude uncertainty from retraining. The numerical solver checks a subset against explicit row resampling.

Each training time is the sum of logged epoch durations for completed fits, including inner validation. Reported medians refer to individual fits and totals sum the durations even when jobs ran concurrently. The image models used shared B200 GPUs and the clinical model used a CPU. Scheduling delays, model setup, checkpoint writes between epochs, final test inference and discarded attempts are outside these timers. Device load varied, so the times should not be used to compare throughput.
