# SST-ReID: Complete Method, Architecture, Training and Reproduction Guide

**Reference implementation:** `head_zoo.py`, key `H13_gem_residual`; paper-facing name `sst_full` in `reviewer_models.py`. **Last verified source snapshot:** November 2026, from the experiment code used for reviewer-controlled experiments. This guide describes the implementation visible in the source, not a hypothetical later architecture.

## 1. Scientific problem and contribution

Person re-identification (Re-ID) takes an observed pedestrian crop as a query and ranks a gallery of other pedestrian crops by identity. This is a **retrieval** problem: the principal metrics are cumulative matching characteristics (CMC) at ranks 1, 5, 10 and mean average precision (mAP). No binary similarity threshold is needed at inference. A pair-classification score, if ever used for exploratory embedding separability, is not equivalent to Rank-k retrieval.

SST-ReID is a global-anchored residual feature extractor. A shared EfficientNet-B0 CNN encodes an RGB crop. One branch produces a learnable generalized-mean-pooled global anchor. A second branch constructs **12 coarse spatial tokens plus one global semantic token**, refines them with two Transformer layers, and projects the result as a learnably scaled residual added to the global anchor. The goal is to test the behavior of a small regional-token budget and residual fusion, **not** to claim the first local–global Re-ID network or universally superior Transformer behavior.

The currently studied architecture is **different from the earlier 320,320-parameter, 384-dimensional predecessor**. The current SST-ReID model has approximately **4.899 million classifier-excluded parameters** and returns a **1280-dimensional L2-normalized descriptor** at 256 × 128 input resolution. The old GFLOPs and latency figures do not apply to this revision.

## 2. Tensor shape conventions

Let a single pedestrian crop be \(\mathbf x\in\mathbb R^{3\times256\times128}\). Tensor shapes below omit batch size \(B\) unless noted.

| Quantity | Symbol | Shape | Meaning |
|---|---|---|---|
| RGB input | \(\mathbf x\) | \(3\times256\times128\) | Resized pedestrian crop |
| Backbone feature map | \(F\) | \(1280\times8\times4\) | Final EfficientNet-B0 feature map |
| 1×1 projected map | \(F_p\) | \(128\times8\times4\) | Reduced channel width |
| Regional pooled grid | \(F_r\) | \(128\times6\times2\) | Fixed adaptive spatial grid |
| Spatial token matrix | \(T_r\) | \(12\times128\) | Twelve coarse geometric regions |
| Position-aware regions | \(\widetilde T_r\) | \(12\times128\) | Regional tokens plus 2D sinusoidal code |
| Semantic token | \(t_s\) | \(1\times128\) | Global semantic context |
| Full token sequence | \(T_0\) | \(13\times128\) | Twelve spatial plus one semantic token |
| Encoder output | \(T\) | \(13\times128\) | Two-layer Transformer output with final LN |
| Token mean | \(v\) | \(128\) | Mean of thirteen refined tokens |
| Projected residual | \(r\) | \(1280\) | Token information mapped to global space |
| GeM anchor | \(g\) | \(1280\) | Channelwise generalized-mean global descriptor |
| Fused feature | \(z\) | \(1280\) | \(g+\alpha r\) |
| Retrieval descriptor | \(\hat z\) | \(1280\) | Unit-L2 identity embedding |

**Important:** The **GeM exponent \(p\) is one learnable scalar shared across channels in the archived implementation**, even though GeM is applied channel by channel. Do not describe this implementation as learning 1280 independent exponents.

## 3. EfficientNet-B0 shared backbone

The implementation calls `torchvision.models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT).features`, which (for the cited torchvision version) corresponds to ImageNet-1K pretrained EfficientNet-B0 feature extraction. The feature map for input \(256\times128\) has \(1280\) channels at spatial resolution \(8\times4\).

During the reviewer-controlled experiments, the backbone was subsequently fine-tuned on each designated Re-ID source **training partition**. The pretrained ImageNet weights are initialization, **not** a pretrained person-Re-ID checkpoint.

The EfficientNet backbone is a shared extractor; the global GeM and regional/semantic residual branches both receive the same \(F\). This avoids independently encoding the input image with a second CNN or ViT backbone.

## 4. Global anchor: learnable GeM

The global branch applies a small positive clamp, a channelwise generalized mean, and the inverse power:

\[
 g_c=\left[\frac{1}{HW}\sum_{i=1}^{H}\sum_{j=1}^{W}\max(F_{cij},\varepsilon)^{p}\right]^{1/p},\quad c=1,\ldots,1280.
\]

The implementation initializes \(p=3\), uses \(\varepsilon=10^{-6}\), and clamps the **learnable scalar** \(p\) to \([1,6]\) on each forward pass. The implementation performs `adaptive_avg_pool2d(...,1).flatten(1).pow(1/p)` after clamping and exponentiation. Thus \(g\in\mathbb R^{1280}\).

GeM provides a global descriptor without explicitly encoding part identity. It is the **anchor** to which token-based residual refinement is added.

## 5. Regional-token generation

A bias-free \(1\times1\) convolution projects the backbone map from \(1280\) channels to \(d=128\):

\[
 F_p=W_{1\times1}*F\in\mathbb R^{128\times8\times4}.
\]

Adaptive average pooling produces a \(6\times2\) map, irrespective of the feature map spatial dimensions:

\[
 F_r=\mathrm{AAP}_{6\times2}(F_p)\in\mathbb R^{128\times6\times2}.
\]

The implementation applies `.flatten(2).transpose(1,2)` to form exactly twelve regional tokens:

\[
 T_r=\mathrm{FlattenTranspose}(F_r)\in\mathbb R^{12\times128}.
\]

These are **geometric feature-map regions**. There is no pose estimator, part detector, occlusion mask, or anatomical correspondence in this stage. The 6×2 grid is a predetermined token budget, not an experimentally established optimum.

## 6. Two-dimensional sinusoidal positional encoding

Each token corresponds to one \((y,x)\) grid position. The 128-channel code allocates \(q=d/4=32\) frequencies to each of four components:

\[
 \omega_k=\exp\left(-\frac{\ln(10000)\,k}{32}\right),\qquad k=0,\ldots,31,
\]

\[
 PE(y,x)=\big[\sin(y\omega),\cos(y\omega),\sin(x\omega),\cos(x\omega)\big]\in\mathbb R^{128}.
\]

The position-aware spatial tokens are

\[
 \widetilde T_r=T_r+PE_{6\times2}.
\]

Only the twelve spatial tokens receive positional encoding. The global semantic token has no spatial \((x,y)\) location and receives no positional code in the canonical implementation. The positional embedding is **fixed, deterministic, and nonlearnable**.

## 7. Single global semantic token

Global average pooling, flattening, a linear mapping \(1280\rightarrow128\), and the SiLU activation construct one additional token:

\[
 a=\mathrm{GAP}(F)\in\mathbb R^{1280},\quad
 s=\mathrm{SiLU}(W_sa+b_s)\in\mathbb R^{128}.
\]

The source implementation is `AdaptiveAvgPool2d(1) -> Flatten -> Linear(1280,128) -> SiLU`, then `[:,None,:]` to obtain \(t_s\in\mathbb R^{1\times128}\). **No second position code is added to this token.**

Concatenate the position-aware spatial tokens and semantic token along the token axis:

\[
 T_0=\mathrm{Concat}(\widetilde T_r,t_s)\in\mathbb R^{13\times128}.
\]

The sequence length is therefore thirteen, **not twelve** after semantic fusion.

## 8. Two-layer lightweight Transformer refinement

SST-ReID passes \(T_0\) through two identical **pre-layer-normalized** Transformer encoder layers. Each has embedding width \(d=128\), four attention heads (head width 32), FFN expansion four (hidden width 512), GELU activation, and dropout probability 0.1. The source uses PyTorch `TransformerEncoderLayer(d_model=128,nhead=4,dim_feedforward=512,dropout=0.1,activation='gelu',batch_first=True,norm_first=True)` followed by two-layer `TransformerEncoder` and one final `LayerNorm`.

For one layer, with incoming tokens \(T\), conceptually:

\[
 U=T+\mathrm{MHA}(\mathrm{LN}(T)),\qquad
 V=U+\mathrm{FFN}(\mathrm{LN}(U)).
\]

The FFN is `Linear(128,512) -> GELU -> Dropout(0.1) -> Linear(512,128) -> Dropout(0.1)`; the attention module also uses dropout. The exact PyTorch layer includes its own residual/dropout routing. The final encoder output has shape \(13\times128\).

The attention matrix is of size \(13\times13\) per head, but the **total network latency is not guaranteed to be lower** than a no-Transformer CNN. The two encoder layers add operator launches, memory access, and parameter cost.

## 9. Residual projection and final descriptor

Let \(T=\mathrm{LN}(\mathrm{Transformer}_2(T_0))\). Token-wise mean pooling computes

\[
 v=\frac{1}{13}\sum_{i=1}^{13}T_i\in\mathbb R^{128}.
\]

A bias-free linear projection converts this to 1280 channels:

\[
 r=W_rv\in\mathbb R^{1280}.
\]

A **learnable scalar** \(\alpha\), initialized to 0.1, controls the contribution of the token residual:

\[
 z=g+\alpha r.
\]

Final feature normalization gives the inference descriptor:

\[
 \boxed{\hat z=\frac{g+\alpha r}{\|g+\alpha r\|_2}\in\mathbb R^{1280}.}
\]

There is no token-wise classification head, no individually supervised local part classifier, and no multiple descriptor concatenation at inference. The **single 1280-dimensional vector** is the retrieval interface.

## 10. Train-time objectives versus inference

For training, the code attaches a batch-normalization neck and identity-classification linear layer to the **fused pre-L2 vector** \(z\). The classification head is discarded for query/gallery embedding extraction. It uses label-smoothed cross-entropy on classifier logits and batch-hard cosine triplet loss on the final normalized descriptor \(\hat z\), with equal weights:

\[
 \mathcal L=\mathcal L_{ID}+\mathcal L_{tri},\qquad \mathrm{label\_smoothing}=0.1.
\]

For any two L2-normalized descriptors, the cosine distance is

\[
 d(\hat z_i,\hat z_j)=1-\hat z_i^\top\hat z_j.
\]

Given a batch, let \(p(i)\) be the hardest same-ID positive (largest distance) and \(n(i)\) the hardest different-ID negative (smallest distance). The batch-hard triplet loss is

\[
 \mathcal L_{tri}=\frac{1}{|B|}\sum_{i\in B}\max\big(0,0.3+d(\hat z_i,\hat z_{p(i)})-d(\hat z_i,\hat z_{n(i)})\big).
\]

This is the intended mathematical description of the implemented hard-mining objective. No separate loss acts directly on each region or on the global semantic token; gradients arrive through the final fusion.

The Market-1501 three-seed reviewer recipe uses seeds **2026, 4203, 8841**; **120 fixed epochs**; Adam base learning rate \(5\times10^{-4}\); pretrained backbone learning-rate multiplier 0.1; weight decay \(5\times10^{-4}\); 5-epoch warmup and cosine decay; and identity-balanced batches (16 identities × 4 images = 64 crops). The implementation uses flipping, padded crop, and random erasing probability 0.5, mixed precision for network forward, separate FP32 loss evaluation, and gradient clipping at norm 5.

Do not assume that all historical datasets use this exact recipe: CUHK03-FBV-S, LaST-FBV-S, and earlier experiments used other configurations.

## 11. Query-to-gallery evaluation

For a single query crop \(q\) and gallery crop \(g_j\), compute descriptors \(\hat z_q,\hat z_{g_j}\) and cosine similarity

\[
 s(q,g_j)=\hat z_q^\top\hat z_{g_j}.
\]

Rank candidate galleries by descending similarity. Rank-1, Rank-5, Rank-10 are CMC retrieval metrics; mAP averages query-wise average precision computed from the ranked *eligible* gallery list. For conventional cross-camera Re-ID, discard junk entries and same-identity/same-camera gallery entries under the benchmark protocol. For Market-1501 the official raw gallery has 19,732 images; the controlled loader excludes 3,819 junk PID −1 images and retains 15,913 non-junk gallery observations for scoring (including PID 0 distractors). The 3,368 queries are evaluated with their proper gallery exclusions.

Do **not** report high pair-threshold classification accuracy as person Re-ID Rank-1. Query/gallery rankings rather than binary thresholds provide the principal evidence.

## 12. Video feature aggregation

In the evaluated video version, each selected frame yields an L2-normalized image descriptor \(\hat z_t\). The tracklet descriptor is

\[
 z_{track}=\mathrm{L2Norm}\Big(\frac1T\sum_{t=1}^{T}\hat z_t\Big).
\]

This is **mean aggregation**, not a temporal Transformer. The Transformer in SST-ReID mixes *spatial-semantic tokens from one frame*, not frames in time. The iLIDS-VID controlled architecture experiment uses four uniformly spaced evaluation frames per tracklet, with a separate fixed-versus-random *evaluation* sensitivity study. A separate later experiment compares fixed versus random four-frame *training* policies with different tracklet-level optimization; those scores must not be mixed with the original architecture-comparison averages.

The MARS protocol in the manuscript uses a query-exclusive gallery: 12,180 raw testing tracklets, 870 junk, 1,980 queries, 9,330 query-exclusive nonjunk gallery tracklets, 1,840 eligible queries and 140 queries lacking a cross-camera positive. It is not interchangeable with a query-inclusive gallery.

## 13. Experiments and benchmark boundaries

- **Official Market-1501:** standardized cross-camera image retrieval; matched three-seed baselines.
- **Official CUHK03 new protocol (detected):** independent image benchmark; 767 train identities, 700 test identities, 1,400 queries and 5,332 gallery observations. The completed November 26, 2026 six-model table adds EfficientNet-B0 GeM and OSNet controls. This is the principal CUHK03 evidence.
- **iLIDS-VID:** official ten 150/150 identity splits, camera-1 query to camera-2 gallery and frame-pooling protocol; ten-split variability is reported separately from seed variability.
- **MARS:** large-scale video tracklets with a specifically stated query-exclusive gallery convention.
- **Market→MOT20 zero-shot:** custom same-camera temporal-reappearance retrieval (1,610 queries, 13,263 gallery crops; >=30-frame gap) with Market-trained checkpoints. **Not** official MOT20 tracking, cross-camera Re-ID, MOTA, HOTA, IDF1 or identity-switch accuracy. Crop annotation provenance was not fully verified in original audits.
- **CUHK03-FBV-S and LaST-FBV-S:** *custom* visibility-conditioned subsets, not official CUHK03-NP or an official LaST unfiltered comparison. The full crop-filtering rule and all original manifests were incompletely audited. Preserve these only as transparently labeled supplementary results.
- **MSMT17:** results depending on unresolved dataset-use authorization were excluded from the revised primary study. Never silently restore them to a new manuscript.

## 14. Current controlled results (percent)

| Model | Market Rank-1 | Market mAP | CUHK03-NP Rank-1 | CUHK03-NP mAP |
|---|---:|---:|---:|---:|
| EfficientNet-B0 AvgPool | 91.87 ± 0.17 | 80.96 ± 0.01 | 56.71 ± 0.77 | 55.34 ± 0.18 |
| EfficientNet-B0 GeM | 91.03 ± 0.19 | 79.04 ± 0.06 | 56.21 ± 0.33 | 54.23 ± 0.18 |
| SST-ReID, no Transformer | 92.27 ± 0.10 | 81.54 ± 0.10 | 57.60 ± 0.95 | 55.87 ± 0.22 |
| SST-ReID full | 92.04 ± 0.21 | 81.33 ± 0.09 | 57.29 ± 0.07 | 55.39 ± 0.21 |
| OSNet-x0.25 | 73.86 ± 0.24 | 51.74 ± 0.15 | 16.10 ± 0.30 | 17.43 ± 0.03 |
| OSNet-x0.5 | 87.18 ± 0.16 | 71.16 ± 0.19 | 35.43 ± 0.33 | 34.82 ± 0.16 |

All numerical entries are recorded aggregate evidence, **not** an independent reproduction of inference on the original image files in this archive. Strong claims about OSNet inferiority are inappropriate until the exact initialization/training differences are accounted for; author-published OSNet reference weights and local matched runs are separate experimental settings.

A unified batch-one GTX 1080, FP32 profile reported 4.899 M classifier-excluded parameters, approximately 0.565 GFLOPs, 12.61 ms/crop (79.31 FPS) for full SST-ReID, versus 4.010 M, 0.543 GFLOPs, 10.36 ms/crop for EfficientNet-B0 AvgPool and 4.502 M, 0.554 GFLOPs, 11.42 ms/crop for SST-ReID without Transformer. Thus the full model is **slower than the backbone and the no-Transformer control** in the tested environment.

## 15. Architectural ablations and what they prove

The no-Transformer control retains adaptive-grid tokens, positional encoding, semantic token, mean pooling, the learnable projection, scalar fusion and GeM anchor. The Transformer blocks alone are replaced with `Identity`. This isolates the **incremental effect of Transformer interaction**, not the entire residual branch. On Market-1501 and CUHK03-NP, removing the Transformer gives slightly higher mAP; on the specific iLIDS-VID four-frame protocol, the full model has a small advantage. The effect is **dataset-dependent**.

The `no_semantic`, `no_pe`, `grid_4x2`, and `grid_8x2` controls alter different components. These experiments are not proof that the original 6×2 configuration is uniquely optimal or that 12 regional tokens are anatomically aligned. Perturbations of frozen queries suggest that all variants degrade with larger shifts or simulated occlusion.

## 16. Recovery, correct checkpoint selection, and reproducibility

1. Locate `07_TRAINED_CHECKPOINTS/CHECKPOINT_INDEX.csv` inside the generated ZIP.
2. Prefer original `reported_epoch.pt` from completed source runs (rather than an incomplete `latest_epoch.pt` or a random download). Check the recorded source domain, model, seed and final epoch.
3. Compare actual SHA-256 against both the index and any run summary. A matching summary hash verifies file association; it does not automatically verify architecture compatibility or accuracy.
4. Use `restore_model.py --checkpoint <absolute_path_to_extracted_pt> --model sst_full --test` in a trusted environment. This strictly loads `state_dict` into the canonical reference architecture, *offline* and without downloading ImageNet weights. It defaults to safe `torch.load(weights_only=True)`. If a trusted local checkpoint contains unsupported NumPy-pickled objects, a separate explicit opt-in can load it; **never** do unsafe loading with untrusted third-party weights.
5. For real evaluation, use the original official dataset files, data preprocessing, identity/camera labels, locked query/gallery manifest and evaluator—not an ad hoc pair-classification test. The helper's random-input forward test verifies architecture compatibility only.
6. Record software versions and exact execution configuration. The collector creates a Python environment package list and optional NVIDIA GPU information but cannot guarantee the precise environment versions from when each historical checkpoint was trained.
7. Copy the generated archive to at least two independent physical storage devices. Use the hash verifier periodically. A ZIP hash proves integrity; it is not a replacement for source control, dataset licenses, or experiment provenance.

## 17. Minimal architecture pseudocode

```python
F = EfficientNetB0_features(x)                      # B x 1280 x 8 x 4
g = GeM(F, p=learnable_p)                           # B x 1280
P = Conv1x1(F, 128)                                # B x 128 x 8 x 4
R = AdaptiveAvgPool(P, 6, 2).flatten(2).transpose(1,2)  # B x 12 x 128
R = R + SinCosPositionCode2D(6, 2, 128)
S = SiLU(Linear(GlobalAvgPool(F), 128))[:,None,:]   # B x 1 x 128
T = concat([R, S], dim=1)                          # B x 13 x 128
T = FinalLN(TransformerEncoder(T, layers=2, heads=4))
r = Linear(mean(T, dim=1), 1280)                    # B x 1280
z = g + learnable_alpha * r                         # B x 1280
embedding = L2_normalize(z, dim=1)                  # B x 1280
```

The source code is authoritative where pseudocode and library implementation details differ. This document should travel together with `head_zoo.py`, `reviewer_models.py`, training source, run metadata, actual model checkpoints and SHA-256 manifests.
