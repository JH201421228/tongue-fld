# Local restart, 8 December 2026

## Study question

How much does a segmented tongue image improve discrimination and ultrasound referral decisions beyond routinely available physiological measurements in the MFF-TDF cohort? Use the provider's ultrasound FLD labels. Previously examined participants remain part of a single internal-validation cohort. An independent cohort is needed for external validation.

## Data and splits

Start from the released CSV and segmented images at MFF-TDF revision ab9806bfa951034a65748e250a7393eaf5349513. Verify participant-to-image mapping, image readability, outcome coding and exact and near-duplicate groups. Sort by source identifier. Generate 10 new stratified five-fold outer repetitions and three stratified inner folds within each outer training set, using prepare.py with base seed 2026120801. Keep duplicates together. All fitted transformations use fitting records only. The first three repetitions are common to all neural and tabular comparisons. Use clinical measurements in their original units, a source-coded sex indicator and derived BMI. Preserve the source sex codes pending documentation.

## Primary comparison and controls

Compare the same LightGBM learner using clinical inputs and clinical plus 332 deterministic image descriptors. Search 7, 15 or 31 leaves and 200 or 500 trees with learning rate 0.03 and L2 penalty 2. Choose by mean inner AUROC; break ties by grid order. Record matched outer predictions. Secondary controls include BMI-only, waist-only, linear and spline clinical logistic regression, image-only LightGBM and four descriptor families alone and added to the clinical predictors. Fit any scaling or spline knots inside each training fold. Use the same folds and tree search budget for the descriptor comparisons.

## Neural comparisons

Use torchvision ConvNeXt-Tiny initialized with the official ImageNet-1K V1 weights. Fine-tune every layer. Compare an image-only classifier with a classifier that concatenates fold-standardized clinical inputs to the pooled image embedding. Resize RGB to 224 by 224, normalize with ImageNet moments and use horizontal flipping only during training. Use batch size 8, AdamW, weight decay 0.01, constant learning rates 0.00003 and 0.0001, and unweighted binary cross-entropy. Run each candidate on the three inner folds with matched seeds across learning rates and input modes. Measure validation log loss after each epoch. Retain the minimum-loss checkpoint's predictions, allow at most 40 epochs and stop after six consecutive epochs without improvement. Select learning rate by pooled inner validation log loss, then refit on all outer training records for the median of that rate's three selected epochs. Score the outer test once. Report the selected rates and epochs, including cap hits.

## Ensemble and inference

Prespecify a two-member probability mean of the clinical-plus-descriptor tree and image-plus-clinical ConvNeXt. Compare its paired outer AUROC and Brier score with each component and with clinical-only models on exactly the same participants and repetitions. Derive 90% and 95% sensitivity thresholds using inner predictions; assess achieved sensitivity and referral burden in outer test records. The combination is a secondary comparison regardless of its observed rank. Report intervals conditional on paired predictions separately from repeat-to-repeat variation. Record subgroup denominators, calibration and decision curves. Secondary analyses, including model explanations and acquisition-shortcut checks, must record available metadata and their limitations.

## Reporting

Treat historical AUROCs as reference points for a discrepancy audit. The former clinical tree, clinical-plus-descriptor tree and stack reached approximately 0.834, 0.918 and 0.927 in a different analysis. Investigate discrepancies with a matched comparison of original versus current feature definitions and fitting rules on the new splits; distinguish changes of cohort, predictors, model family, training, and evaluation. Preserve the results of the frozen protocol, including weaker performance. Any subsequent redesign receives a new version and is reported as exploratory on the previously examined cohort.

For the tabular controls fix C=1 for the BMI-only and waist-only models. For clinical linear and spline logistic regression try C in {0.1, 1, 10}. In the spline model use five quantile knots and cubic B-splines for BMI and waist, with other clinical inputs linear. The four descriptor families use global colour, the regional grid (including its foreground occupancies), standalone mask geometry, and texture. Record held-out operating points using the highest cutoff achieving the target sensitivity in the selected inner predictions. For the neural secondary comparison, 3 repetitions × 5 outer folds × 2 input modes × (2 learning rates × 3 inner folds + 1 refit) gives 210 fits. The probability mean uses the two constituent models' existing predictions.

Train all models locally. Keep raw records, participant predictions and checkpoints private. Track source, the protocol, dependency versions and aggregate results. Confirm ethics, dataset redistribution terms and author details before submission or release. Maintain separate provenance for historical results.
