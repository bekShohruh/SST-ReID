# Provenance and continuation notes

## Canonical current architecture

Source identifier: `head_zoo.py` / `CANDIDATES['H13_gem_residual']`.
Paper-facing name: `sst_full` in `reviewer_models.py`.
Old discarded/predecessor architecture: 384-dimensional, 320k parameters, with 192×64 crops. **Do not overwrite the reference H13 source with this older implementation**.

## Manuscript branches

The kit includes `CURRENT_MANUSCRIPT_OPTIMIZED_TABLES.docx`, which already contains updated historical sections, and `MANUSCRIPT_APPROVED_FIGURE3_VERSION.docx`, which specifically preserves the approved Figure 3 revision. They are *distinct branches*; the collector does **not** auto-merge them. A later Word revision should explicitly preserve both the newest numerical tables and the approved figure; do not infer which is authoritative solely from filename chronology.

## Data integrity and limitations

The original training images are not copied. Only manifests and result metadata are selected. Results on official CUHK03-NP (detected) and custom CUHK03-FBV-S must not be mixed. MARS uses query-exclusive retrieval in the historical manuscript and excludes 140 queries without a valid cross-camera positive; this is not equivalent to the query-inclusive gallery. MOT20 same-camera temporal-reappearance data has unverified original bounding-box annotation provenance. Do not revive MSMT17-derived results without verifying data-use authorization.

## New November 26 CUHK03 results

The latest uploaded 9-run CUHK03 evidence (EfficientNet-B0 GeM and OSNet-x0.25/x0.5 across three seeds) is included in `reference_evidence` and is not present in some earlier manuscript versions. The new aggregate values are 56.21±0.33/54.23±0.18 (GeM), 16.10±0.30/17.43±0.03 (OSNet-x0.25), and 35.43±0.33/34.82±0.16 (OSNet-x0.5), Rank-1/mAP respectively. Treat them as outputs recorded in the supplied evidence, not freshly reproduced here.

## Checkpoint status

No trained checkpoint weights were attached to this archival kit. They exist only if the collector finds them under the local Windows research folders. If the resulting `CHECKPOINT_INDEX.csv` is empty, your ZIP is an evidence+source backup **without model weights**. That situation must be resolved before describing the archive as a successful trained-model recovery backup.
