NIRA supplementary analyses and source data

This archive accompanies the NIRA manuscript and provides the evidence behind
its calibrated merge-or-review decisions. Three complementary analyses connect
the method's calibration behaviour, reference construction and practical value:

1. Calibration variation describes coverage across repeated calibration draws
   and trained models, complementing the model-mean results in the manuscript.
2. Reference-kernel analysis characterises the score distributions represented
   by the candidate-pool references and their role in noise identification.
3. Decision-cost analysis quantifies the trade-off between automatic merging,
   wrong merges and curator review under the fixed singleton policy.

All analyses use the frozen alignment models and calibration outputs evaluated
in the manuscript. The archive includes the numerical outputs and scripts needed
to regenerate the three supplementary tables directly.

Reproduce the tables

From the archive root, run:

    python paper/revision_eswa_major_20261207/summarize_revision.py

The script reads 72 main result files in pilot/runs/label_free_v3/main and 16
reference-diagnostic files in pilot/runs/label_free_v4_eswa/kernel_diagnostics.
The main results retain all 20 calibration draws and their training identifiers.
The resulting tables are written to paper/tables:

    tab_calibration_variation.tex
    tab_kernel_approximation.tex
    tab_decision_cost.tex

Their CSV source data are written to paper/revision_eswa_major_20261207:

    calibration_split_values.csv
    kernel_diagnostic_values.csv
    decision_split_values.csv

Recompute the reference-kernel diagnostics

Supply the frozen model exports and public name vectors in the layout used by
the calibration code, then run:

    python pilot/scripts/eswa_major_kernel_diagnostics.py --draws 5

The diagnostics cover four benchmarks and two base models at training seed
3408, with five calibration draws per mechanism. The diagnostic seed is
20261207 with fixed per-mechanism offsets. The script uses a saved dot-score
matrix when available and otherwise reconstructs it from the frozen export.
Ordinary reference construction and calibration use candidate scores and
observed labels. Benchmark labels support evaluation and the explicitly
labelled gold-purged reference comparison. Direct and cached posterior
calculations are checked to tolerance 1e-8 on each model's first draw.

The model-export fields are joint (floating-point fused embeddings), ent_idx
(row entity IDs), and test_ill (two-column benchmark reference pairs). The code
release documents model training and benchmark preparation. An anonymized
review copy is available at:

    https://anonymous.4open.science/r/noisy-seed-calibration/

Runtime: Python 3.12.10, NumPy 2.5.3 and SciPy 1.18.1. The figure script uses
Matplotlib 3.11.1. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS
to 4 for the reference-kernel diagnostic run.

Interpret the summaries

Draw-level percentiles describe split-to-split variation of the same trained
models. Reference distances and gold-fitted posterior comparisons characterise
the empirical two-view model and its reference kernels. The identification and
coverage conditions are specified in the manuscript. Decision costs evaluate
the fixed singleton policy at the stated error-to-review cost ratios, using
the reported merge and wrong-merge shares of all test entities.
