NIRA supplementary analysis archive, ESWA major revision, 2026-12-07

This archive contains the source and numerical observations for three added
tables: calibration-draw variation, reference-kernel approximation, and decision
cost. The original trained models and primary calibration results are fixed.

Recreate the three added tables and their CSV source data from deposited results:

    python paper/revision_eswa_major_20261207/summarize_revision.py

Inputs are the 72 main JSON results in pilot/runs/label_free_v3/main and 16
reference-diagnostic JSON files in pilot/runs/label_free_v4_eswa/kernel_diagnostics.
Outputs are written to paper/tables and paper/revision_eswa_major_20261207.
The main JSON files preserve all 20 draws and training identifiers. Absolute
local path metadata has been normalised to project-relative paths; numeric
observations have not been changed.

To recompute the added kernel diagnostics, supply the frozen model exports and
public name vectors in the layout used by the main calibration code, then run:

    python pilot/scripts/eswa_major_kernel_diagnostics.py --draws 5

The script uses all four benchmarks and both base models at training seed 3408,
five fresh calibration draws for each mechanism, and the diagnostic seed
20261207 with fixed per-mechanism offsets. It reads a saved dot-score matrix
when present and otherwise reconstructs it from the frozen export. True-match
labels are used only for evaluation and the explicitly labelled gold-purged
reference comparison. The ordinary reference construction and calibration use
candidate scores and observed labels. A direct/cached posterior comparison is
asserted to tolerance 1e-8 on the first draw of every model.

Model exports, public benchmark/name files and source LLM annotations are not
duplicated here. The model-export schema is joint (float fused embeddings),
ent_idx (row entity IDs), and test_ill (two-column benchmark reference pairs).
The full original calibration release contains its training/data instructions.
This archive supports table regeneration without those model exports.

Runtime of the added analyses: Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1.
Matplotlib 3.11.1 is used for the revised figure label. Set OPENBLAS_NUM_THREADS,
OMP_NUM_THREADS and MKL_NUM_THREADS to 4 for the added kernel diagnostic run.

The main manuscript states the assumptions of the identification and coverage
results separately. Gold-fitted posterior differences and empirical reference
distances are diagnostics, not observations of the true population posterior.
The repeated-split percentiles are descriptive, not independent-replicate
confidence intervals. Decision cost is evaluated for a fixed singleton policy;
no test labels select a policy or a restart.
