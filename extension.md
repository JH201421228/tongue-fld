# Exploratory extension, 16 December 2026

The December 8 protocol and its B200 amendment define the primary study.
This extension was designed after inspecting its results. It uses the same
participants and splits. Performance targets for internal review are 0.9255
for fusion and 0.9275 for the probability ensemble. These earlier estimates
used different development procedures. They are objectives, never floors
on reported scores or inclusion criteria. Report every arm, including
failures. Keep manuscript comparisons within the current study.

## GPU plan

On the first three repetitions of five outer folds, train a gated
ConvNeXt-Tiny using the same nine clinical measurements, fold-specific
standardisation and verified ImageNet weights. Use a tight bounding box
(maximum RGB above 10), bicubic 384 square input, random horizontal flips,
ImageNet normalisation and no colour jitter. The learned 64-dimensional
clinical embedding gates the 768 image features and enters the head.
Use binary cross entropy, AdamW (weight decay 0.01), batch eight, BF16
autocast, a two-epoch warmup then cosine decay through epoch 50 to a
5% floor. Peak rates are 3e-5 (encoder) and 3e-4 (head). The same schedule
prefix applies during refits. Use three inner fits at a fixed learning-rate
schedule. Keep the 50–100 epoch rule, patience 15 from the start. Select
the median of the three minimum inner two-view log-loss epochs. Refit on
outer training participants for that duration with three distinct seeds.
For each seed average the probabilities of original and flipped views.
Average across seeds. Pair the result with the existing clinical plus
descriptor tree using a fixed 50:50 probability mean. No outer data enter
any fitted choice. Save first-seed single-view and two-view comparisons.
Report mean pooled AUROC across repetitions, Brier score, paired gains
and variation across repetitions. Incomplete runs are provisional.

After the main 90 fits, evaluate two controls on repetition 1, five folds,
three inner fits and one refit each. Use a full-frame gated 384 model
and a cropped 384 linear concatenation model. Compare these with the
matched first seed of the gated crop. Use the existing 224 model as
context only as multiple training settings differ. Total 130 fits.
One shared GPU at a time per gpu-scheduling.md. Record every attempt,
epoch, selection, execution environment, output digest and fold score.

## CPU plan

Use the fixed nested tree grid on all five folds of the first repetition.
Compare refitting on greyscale and foreground grey-world channel balancing
with the original colour model. Evaluate fixed original models under
foreground intensity factors 0.8 and 1.2. For a negative control use ten
independent permutations of the complete target vector, regenerate the
stratified five outer and three inner folds for each permutation, and
rerun tuning, refitting and scoring of both clinical and combined trees.
Reuse only deterministic label-free features. This is a pipeline sanity
check. Ten permutations cannot establish a small tail probability.
No acquisition-batch labels are available.

## Records

Keep raw inputs, participant outputs and weights in restricted storage.
Version aggregate results, hyperparameters, loss histories, checksums and
reproduction code. Review redistribution rights separately before publication.
