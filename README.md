# NIRA: calibration code, annotations and numerical results

This material accompanies *When Modalities Disagree: Noise-Identifiable Conformal Calibration for Multi-Modal Entity Alignment with Noisy Seeds* by Yanbo Bian, Hengrui Yu, Dengyuan Liu and Zhihai Wang.

## What is new in version 1.2.0

Version 1.2.0 completes the reproducibility materials for the current experiments. It contains code, recorded numerical observations and documentation. Manuscript PDFs, manuscript LaTeX sources, submission files and author title pages are not part of this deposit.

- **Reference-kernel diagnostics.** `pilot/scripts/eswa_major_kernel_diagnostics.py` and 16 recorded JSON outputs cover eight benchmark/model combinations. Five fresh draws per mechanism give 160 diagnostic records across random, look-alike, mixed and LLM annotation noise. The records include reference contamination, marginal/joint discrepancy, gold-purged comparisons and quantile checks.
- **Calibration variation and decision cost.** `paper/revision_eswa_major_20261207/summarize_revision.py` regenerates the three accompanying numerical tables and their CSV source data from the existing main results and new diagnostics. Training and earlier calibration observations are unchanged.
- **Decision implementation.** The direct and cached evaluators use the prespecified singleton merge policy consistently. Cost is computed from the resulting decisions. The default target and cost-ratio results remain unchanged.
- **Table and plotting programs.** The main table generator includes normalised decision cost; the shared-score comparison figure uses the current labels and an explicit panel-alignment check.
- **Metadata.** Citation information lists the four authors in their current order. Earlier versioned releases remain available unchanged.

Recreate the added numerical tables and source data from the deposited observations:

```text
python paper/revision_eswa_major_20261207/summarize_revision.py
```

The command reads the 72 existing `label_free_v3/main` JSON files and the 16 `label_free_v4_eswa/kernel_diagnostics` files. It needs no trained embedding export. To recompute the kernel measurements themselves, supply the external benchmark/name files and frozen exports described below, then run `python pilot/scripts/eswa_major_kernel_diagnostics.py --draws 5`.

The recorded diagnostic analysis used Python 3.12.10, NumPy 2.5.3 and SciPy 1.18.1. Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 4 for that diagnostic command. These diagnostic execution settings are separate from the v1.1.0 reanalysis settings documented below.

## What is new in version 1.1.0

Version 1.1.0 adds the analyses of the revised manuscript. The trained models and the calibration draws of every earlier method are unchanged.

- **Main analyses rerun** (`pilot/runs/label_free_v3/main`, 72 files). The rerun adds:
  - six baselines that receive the same two scores as NIRA: name filtering, name weighting, two-score selection, two-score weighting, a two-view Gaussian mixture and a kernel-free two-view EM;
  - a mixed-noise setting (half random, half look-alike);
  - diagnostics of the model assumptions.
- **Exact reproduction of the earlier results.** Every earlier method and field reproduces `label_free_v2` exactly: 526,080 values compared, maximum absolute difference 0 (`paired_audit_v2_v3.json`).
- **Three new sweeps**, each with 10 calibration draws per configuration:
  - `label_free_v3/init`, 48 files: EM starting points and iteration caps;
  - `label_free_v3/ci`, 16 files: dependence between the two views;
  - `label_free_v3/scoredep`, 24 files: corruption that falls preferentially on hard entities.
- **Summaries quoted in the manuscript:** `summary_v3.json` and `sweeps_summary.json`.
- **Supporting measurements:**
  - `scalability.json`: calibration time up to one million candidates;
  - `hardness_auc.json`: scale-free hardness of the corrupted seeds, for the sweep and for the LLM annotator.
- **New programs:**
  - `revision_v3.py`, `audit_v3.py`, `summarize_v3.py`, `summarize_sweeps_v3.py`, `scalability.py` and `hardness_auc.py`;
  - the figure scripts `fig7_same_inputs.py` and `fig8_assumptions.py`.
- **Updated programs:** `analyze_ext.py`, `robust_sweep.py`, `make_tables.py` and `figs/style.py`.

## Included observations and code

- The four `annot_*.jsonl` files contain the original model annotations. The corresponding `items_*.jsonl` files preserve the source entities, candidate ordering and names shown to the annotator.
- `pilot/runs/label_free_v3/main` contains the 72 main analysis files of the revised manuscript. Each model/noise analysis uses 20 calibration draws.
- `pilot/runs/label_free_v3/init`, `ci` and `scoredep` contain the revision sweeps. Each configuration uses 10 calibration draws.
- `pilot/runs/label_free_v2/robust` and `hparam` contain the complete 48-file robustness sweep and the 48-file hyperparameter sweep, with 10 calibration draws per configuration.
- `pilot/runs/label_free_v2/main` holds the 72 analysis files of version 1.0.0, which `label_free_v3/main` reproduces exactly.
- `paper/figs/source_data` contains the numerical data of all seven data figures. The complete numerical outputs preserve training-seed and calibration-draw information, including the error fraction among merged entities.
- The deposit includes the calibration programs, the reanalysis and revision drivers, the table generator and all seven figure scripts. The trained models were kept fixed in every reanalysis.

The public benchmark releases, image features and trained embedding exports are not duplicated in this archive. The analysis accepts the embedding-export schema below. Base-model training follows the configurations described in the manuscript and the official RULE and PMF implementations. Training seeds are 3408, 1234 and 2025. Model-export names identify the model, benchmark, training noise and training seed.

## Numerical environment

The corrected analysis of version 1.0.0 was run with Python 3.12, NumPy 2.5.3 and SciPy 1.18.1, and plotting used Matplotlib 3.11.1.

The revision analyses of version 1.1.0 were run with Python 3.12.10, NumPy 2.4.6, SciPy 1.16.3 and Matplotlib 3.10.8. They reproduce every earlier value exactly.

Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 2 to match the reanalysis runtime. The `--verify` and `--verify-all` options compare the reference and cached computations on the same real inputs.

## Recreate tables from the deposited numerical outputs

Extract the archive while preserving its directory structure, then run:

```text
python -I paper/make_tables.py
```

The generator reads:
- the 72 main results of `label_free_v3`;
- the 48 robustness outputs and 48 hyperparameter outputs of `label_free_v2`;
- the EM-start sweep in `label_free_v3/init`;
- `label_free_v3/scalability.json`.

It does not fall back to older numbers.

The seven data figures can be recreated from the included numerical outputs without the embedding exports:

```text
python -I paper/figs/fig2_mechanism.py        # LLM noise in the two-view plane
python -I paper/figs/fig3_calibration_map.py  # coverage and set size of all methods
python -I paper/figs/fig4_identification.py   # noise rate and mechanism recovery
python -I paper/figs/fig5_decisions.py        # automatic merges
python -I paper/figs/fig6_robustness.py       # target level, calibration size, noise rate
python -I paper/figs/fig7_same_inputs.py      # baselines with the same inputs; EM starting points
python -I paper/figs/fig8_assumptions.py      # checks of the model assumptions
```

The standalone panel-alignment auditor from the local `nature-figure` skill is bundled with these scripts. Each export must pass its alignment gate. Regenerating the mechanism observations themselves with `fig2_data.py` additionally requires the indicated frozen model export and name files.

## Recompute calibration from model exports

An export is a NumPy `.npz` file with:

- `joint`: the final fused entity-embedding matrix, with one row per `ent_idx` entry;
- `ent_idx`: entity identifiers in embedding-row order;
- `test_ill`: a two-column array of clean reference correspondences, used to define experimental corruption and measure coverage;
- any other arrays retained by the original training export are ignored by calibration.

For example, from the archive root:

```text
python -I pilot/scripts/run_calibration_fast.py --verify pilot/scripts/analyze_ext.py pilot/runs/ext/rule_zh_en_syn0.5_s3408.npz pilot/data pilot/runs/label_free_v2/main/rule/zh_en_syn0.5_s3408 0.5 --split zh_en
```

The name-token files are supplied by the benchmark releases. For FB15K--DB15K, pass the prepared English name-token mapping with `--names`. For LLM annotations, pass the corresponding `annot_*.jsonl` file with `--cal_labels`.

When all exports and benchmark name files are present, the complete analysis can be recomputed with:

```text
python -I pilot/scripts/recheck_label_free.py --workers 4
```

Existing completed outputs are reused. Recomputing a completed result requires using a fresh output directory or moving that specific result aside first. The source `analyze_ext.py` can also run directly without caching; cached functions only reuse bin membership and exact sorted-row candidate counts.

## Revision analyses (version 1.1.0)

Steps 1 and 5 below need the frozen embedding exports. Steps 2–4 run on the deposited outputs alone.

1. Rerun the main analyses and the three sweeps from the embedding exports, without retraining:

   ```text
   python -I pilot/scripts/revision_v3.py --workers 4 --stage all
   ```

   `--stage` selects `main`, `init`, `ci` or `scoredep`. Completed outputs are reused.

2. Check that the rerun reproduces every value of `label_free_v2` and writes `paired_audit_v2_v3.json`:

   ```text
   python -I pilot/scripts/audit_v3.py
   ```

3. Write the summaries quoted in the manuscript:

   ```text
   python -I pilot/scripts/summarize_v3.py
   python -I pilot/scripts/summarize_sweeps_v3.py
   ```

4. Time the calibration steps on random embeddings, up to one million candidates:

   ```text
   python -I pilot/scripts/scalability.py pilot/runs/label_free_v3/scalability.json --threads 8
   ```

5. Compute the hardness AUC of the corrupted seeds, for the sweep and for the LLM annotator:

   ```text
   python -I pilot/scripts/hardness_auc.py
   ```

The timings in `scalability.json` were measured on an Intel Core i9-14900HX laptop CPU with eight threads. They depend on the hardware.

## Annotation provenance

The annotator was Qwen3-4B-Instruct-2507, using the Q4_K_M GGUF quantization and greedy decoding through llama.cpp. The prompts and decoding parameters are in `llm_annotate.py`; the candidate lists in `items_*.jsonl` are preserved without regeneration. To rerun annotation, set `--server-exe` and `--model` to local installations of llama.cpp and the stated model. No new annotation was generated during the calibration correction.

## Gold-label boundary

Synthetic corruption and evaluation use gold reference correspondences. The calibration method observes noisy seed targets, alignment scores and name similarities. Uniform reference-kernel sampling retains every sampled pair, including any accidental true matches, without consulting the clean correspondence index. The hard-kernel shortlists exclude observed seed targets, not gold targets.

## Quantile implementations

The unweighted oracle, naive and reliability-filtered reference calibrations use NumPy linear quantile interpolation at the adjusted empirical level min(1, (1-delta)(1+1/n)), with the retained sample count for filtering. NIRA uses the discrete weighted quantile written in the manuscript. These numerical conventions are preserved explicitly in the released analysis code.

## Metric denominators

`dec_merge` is the merged fraction of all test entities. `dec_wrong` is the fraction of all test entities that are merged incorrectly. `dec_merge_err` is the error fraction among merged entities, computed within each calibration draw before aggregation. The coverage bound controls the second quantity through miscoverage; it does not provide the same bound for the third quantity.

## Archive manifest

The archive includes a SHA-256 manifest for the included observations, code and numerical files. LLM server logs, local model weights, temporary score matrices and private runtime paths are excluded.


## Versioned deposit and citation

Version: **1.2.0**. Release date: **2026-12-08**. Versions 1.1.0 (2026-12-06) and 1.0.0 (2026-10-24) remain available unchanged.

- Repository: https://github.com/bianyanbo44-afk/nira-entity-alignment
- Versioned record: https://github.com/bianyanbo44-afk/nira-entity-alignment/releases/tag/v1.2.0
- Previous versions: https://github.com/bianyanbo44-afk/nira-entity-alignment/releases/tag/v1.1.0 and https://github.com/bianyanbo44-afk/nira-entity-alignment/releases/tag/v1.0.0
- Citation metadata: `CITATION.cff`
- Dataset-to-file mapping and access routes: `DATA_INVENTORY.json`
- Integrity: `MANIFEST.sha256.json` lists every deposited file with its SHA-256 digest.

This is a versioned GitHub deposit. No DOI has been assigned. The release download contains the same calibration observations and numerical results as the repository. Future scientific changes will receive a new version.

## Reused public sources

- [RULE official implementation](https://github.com/XLearning-SCU/2026-ICLR-RULE).
- [PMF official implementation and benchmark download instructions](https://github.com/ninibymilk/PMF-MMEA): DBP15K names, alignments and image features, and the MMKG FB15K--DB15K release used here.
- [KG-BERT name mapping](https://github.com/yao8839836/kg-bert): `FB15k_mid2name`, used to obtain Freebase entity names.

The external benchmark downloads, pretrained annotation-model weights and frozen entity embeddings are not mirrored in this deposit. The recorded annotations, candidate lists and all numerical outputs needed to recreate the manuscript tables and the seven data figures are deposited. Repeating base-model training or recalibration from embeddings requires the external inputs described above.

## Rights and provenance

See `LICENSE_NOTICE.md`. The protocol files are historical experiment records. The final analysis is specified by the manuscript together with:
- the `label_free_v3` outputs (main analyses and revision sweeps);
- the additional `label_free_v4_eswa/kernel_diagnostics` observations and the summary program in `paper/revision_eswa_major_20261207`;
- the robustness and hyperparameter outputs of `label_free_v2`. Earlier numerical outputs are included for the paired audit and are not used to generate the final tables.
