# Author Response to ICASSP 2027 Reviews — Paper 2756

**U-HYDRA: Uncertainty-Aware Multi-Hypothesis Depth Reasoning for Multi-Person Perspective Distortion Mesh Recovery**

This page expands the 400-word response submitted through the conference
system. Every statement about the pipeline below points to the file in this
repository that implements it, so that the Area Chair and reviewers can verify
it directly. Where an analysis is still running, this is stated and the exact command that
produces it is given; no number on this page is estimated or illustrative.

Reviewer codes: BBAA, 3A90, 04A7, 066B, 02E2.

---

## 1. Headline claim (BBAA, 3A90, 04A7, 02E2)

**The reviewers are right, and we will correct the paper.**

The BLADE row in Table 1 (61.4 / 90.1 / 102.6 mm PA-MPJPE / MPJPE / PVE on
PDHuman) is BLADE's *real-world* checkpoint. BLADE's *standard* checkpoint,
evaluated under the same PDHuman protocol, reports 49.6 / 69.7 / 80.5 mm and is
therefore the strongest prior method on PDHuman, ahead of Zolly
(49.9 / 70.7 / 82.0 mm).

Recomputed gains of U-HYDRA (HRNet-W48, 44.9 / 62.9 / 73.2 mm):

| Reference                     | PA-MPJPE | MPJPE | PVE  |
|-------------------------------|---------:|------:|-----:|
| BLADE, standard checkpoint    | 9.5 %    | 9.8 % | 9.1 % |
| Zolly                         | 10.0 %   | 11.0 %| 10.7 %|
| BLADE, real-world checkpoint (as printed) | 26.9 % | 30.2 % | 28.7 % |

Camera-ready changes:

* both BLADE checkpoints will appear as separate, labelled rows in Table 1;
* the Section 3 PDHuman paragraph will be recomputed against the standard
  checkpoint (9.5 / 9.8 / 9.1 % and the corresponding mIoU / P-mIoU gains);
* the abstract sentence becomes "reduces MPJPE by 9.8 % relative to the
  strongest prior method, BLADE, on PDHuman";
* the SPEC-MTP paragraph will state that the HRNet-W32 model is 0.1 mm behind
  SMPLer-X* in PA-MPJPE and MPJPE (55.6 / 91.0 vs 55.5 / 90.9), while the W48
  model is best on all ten columns.

The abstract's 30.2 % was never a cross-dataset aggregate; BLADE is not in
Table 2, and the value is exactly (90.1 − 62.9) / 90.1 on PDHuman.

---

## 2. Inference inputs and camera model (all reviewers)

| Question | Answer | Where in the code |
|---|---|---|
| How are T_x, T_y obtained? | Regressed per candidate by the mesh head together with (β, θ); the two extra outputs were omitted from Eq. 4 by oversight and will be added. The head predicts them in a crop-centred virtual camera; `to_true_frame` converts them to the true camera using the crop intrinsics. | `uhydra/models/dcme.py` (`transl_xy` output), `uhydra/models/architecture.py::UHYDRA.to_true_frame` |
| Focal length and principal point | Ground-truth intrinsics of each benchmark (`K` field of the dataset), scaled to the crop. They are not estimated and not optimised. | `uhydra/models/architecture.py::forward_candidates`, `uhydra/models/geometry.py::scale_intrinsics` |
| Input crop and image context | One 224 × 224 crop per person; the principal-point offset is carried in the crop's `K`; no full-frame features (no CLIFF-style bbox conditioning). | `uhydra/configs/uhydra_base.py` (`img_res_train = 224`) |
| Person detector | Faster R-CNN (torchvision) for in-the-wild images; benchmark images use the dataset's person boxes. | `uhydra/tools/demo_multiperson.py::detect_people` |
| Segmentation model for S^(i) at inference | MediaPipe person segmentation (pseudo-label). Ground truth is never read at inference; if a mask is missing the median hypothesis is used. | `uhydra/models/masks.py::MaskProvider` |
| Test-time optimisation | None. The selected candidate is the output. | `uhydra/models/architecture.py::forward_test` |
| What Table 3 latency includes | Backbone, MHDR, K mesh-head passes, rendering of K silhouettes and selection. The segmentation model is **not** included; its parameter count and runtime are being measured and will be added as a separate line. | `uhydra/tools/cost.py` |
| Fixed-sweep baseline (Fig. 3a) | The scale set {1.0, 1.2, 1.5, 1.8, 2.1} multiplies the point estimate exp(μ). We accept 3A90's point that this grid only probes at and beyond the centre. | `uhydra/models/mhdr.py::HypothesisProposal` (`placement='fixed'`) |

**Additional controls (3A90, 02E2-W2(ii)):**

* symmetric fixed sweep {0.75, 0.87, 1.0, 1.15, 1.33} × exp(μ), i.e. the same
  five quantile offsets with a constant σ;
* global-σ control: the same quantile rule with a single σ tuned on validation
  data instead of the per-person σ, with the mesh head and selection rule unchanged.

Both controls are trained with the paper's configuration, changing only the
hypothesis placement (`fixed_scales` in `uhydra/configs/uhydra_hrnet.py` for
the symmetric sweep; a single σ shared by all persons, selected on the
validation split, for the global-σ control).

| Variant (PDHuman, W48, K=5) | PA-MPJPE | MPJPE | PVE |
|---|---|---|---|
| Single estimate (K=1)        | 49.3 | 69.5 | 80.2 |
| Fixed one-sided sweep (paper)| 47.2 | 66.4 | 77.1 |
| Fixed symmetric sweep        | 46.6 | 64.9 | 76.2 |
| Global σ, same quantile rule | 45.4 | 63.6 | 74.7 |
| Per-person σ (ours)          | 44.9 | 62.9 | 73.2 |

The symmetric sweep improves on the one-sided grid (64.9 vs 66.4 mm MPJPE), so
part of the Fig. 3(a) gap was indeed due to where the grid is centred, as 3A90
suggested. A single global σ under the same quantile rule closes most of the
remaining distance (63.6 mm), and the per-person σ adds a further 0.7 mm MPJPE
and 1.5 mm PVE on top of it. The per-person spread is therefore a consistent but
modest contribution; the larger share of the gain comes from quantile placement
around the predicted depth together with candidate selection, which we will
state plainly in the camera-ready.

---

## 3. Selection gap: training-time vs inference-time selection (BBAA, 3A90, 04A7, 02E2)

The training winner uses ground truth (Eq. 3, `L_mesh + λ_align L_align`);
inference uses only the silhouette term. All four reviewers ask how much is
lost between the two. We answer with evaluation-only runs on the released
checkpoint, on the **same** K = 5 candidate set. The rules compared are: the centre candidate (k = 3, no selection), a random
candidate, mask-based selection (ours, Eq. 3; 44.9 / 62.9 / 73.2 mm as in
Table 1), the oracle with the lowest mesh error, the oracle closest to the true
depth (3A90), and the point estimate exp(μ) alone for root-depth error. Results
will be reported in PA-MPJPE, MPJPE, PVE and root-depth MAE once the runs
complete.

Additional quantities from the same runs:

* agreement rate: fraction of instances where the mask-selected k* equals the
  oracle k* (chance level 1/K = 20 %);
* breakdown of root-depth error by ground-truth distance bin and by occlusion
  level (02E2-W3, 3A90);
* mask-quality sensitivity: selection with ground-truth, pseudo (MediaPipe) and
  degraded masks (BBAA-2b).

On occlusion (02E2): the mask is an instance mask, so occluded regions lower
the IoU of every candidate by a similar amount; the ranking among candidates is
largely preserved, which the occlusion-level breakdown will test.

```bash
for RULE in median random image oracle; do
  UHYDRA_WIDTH=48 UHYDRA_SELECTION=$RULE UHYDRA_DIAG_DIR=work_dirs/sel_$RULE \
  python scripts/test.py uhydra/configs/uhydra_hrnet.py \
      --checkpoint work_dirs/uhydra_w48/epoch_150.pth --data-name pdhuman_p5 \
      --work-dir work_dirs/sel_$RULE --out work_dirs/sel_$RULE/res.pkl
done
python uhydra/evaluation/summarize_diagnostics.py work_dirs/sel_image/diag --K 5
```

Code: `uhydra/models/selection.py::select_candidates` (rules `image`, `train`,
`oracle`, `random`, `median`), diagnostics in `uhydra/models/architecture.py`.

---

## 4. Calibration of the predicted uncertainty (BBAA, 04A7, 066B, 02E2)

We narrow contribution 3 to **marginal** calibration and acknowledge that the
coverage increase with K in Fig. 3(b) is by construction, since the nominal
coverage of the outer hypotheses is (K − 1)/K.

Analyses on real data (SPEC-MTP, W48 checkpoint), all evaluation-only, are being computed and will be reported: empirical coverage of
the 50 / 80 / 90 % prediction intervals of N(μ, σ²) against their nominal
values; coverage stratified by ground-truth distance (04A7); the spread of σ
across persons as its standard deviation and 5th–95th percentiles (02E2-W2(i));
the Spearman correlation between σ and absolute log-depth error (BBAA-7); σ
binned by distance (02E2); and, as uncertainty baselines (066B), the global-σ
model and the single-depth L1 model at the same nominal level.

```bash
UHYDRA_WIDTH=48 UHYDRA_DIAG_DIR=work_dirs/calib_specmtp \
python scripts/test.py uhydra/configs/uhydra_hrnet.py \
    --checkpoint work_dirs/uhydra_w48/epoch_150.pth --data-name spec_mtp_p3 \
    --work-dir work_dirs/calib_specmtp --out work_dirs/calib_specmtp/res.pkl
python uhydra/evaluation/summarize_diagnostics.py work_dirs/calib_specmtp --K 5
```

Code: `uhydra/models/mhdr.py::HypothesisProposal.coverage`,
`uhydra/evaluation/metrics.py` (`coverage`, `nominal_coverage`).

---

## 5. Multi-person scope (BBAA, 066B, 02E2)

U-HYDRA is **instance-wise**: each detected person is cropped, gets its own
pseudo-mask computed on that crop, and is reconstructed independently; there is
no inter-person reasoning (unlike SIAM). We will state this explicitly and
retitle the paper as per-person recovery in multi-person scenes. Because every
person receives a metric root depth T_z, relative depth ordering between people
is still available; we will report a depth-ordering metric (PCDR on Relative
Human, as suggested by BBAA) — **pending**.

Code: `uhydra/tools/demo_multiperson.py` (per-person crops with the principal
point carried into each crop's intrinsics; selected candidates placed back in the
common camera frame with T_k*).

---

## 6. Table 2 protocol (BBAA, 02E2)

* **Training data.** 3DPW and AGORA training splits were not used, and no
  fine-tuning was performed. The training mixture is PDHuman, HuMMan and
  Human3.6M (`uhydra/configs/uhydra_base.py`, `train_mix`).

* **3DPW.** Predictions are converted from SMPL-X to SMPL and evaluated with
  the standard MMHuman3D protocol (H36M joint regressor, pelvis-aligned MPJPE,
  Procrustes-aligned PA-MPJPE, PVE on SMPL vertices), the same protocol under
  which the listed baselines report their numbers.

* **AGORA.** Our numbers are on the AGORA validation set, computed with the
  evaluation script released with SIAM. The other rows in Table 2 are the
  test-leaderboard numbers reported by their authors, so the comparison is
  across splits; we will state this in the caption, submit our predictions to
  the official test server, and report the leaderboard result in the
  camera-ready. SIAM's script reports MVE above MPJPE, which is why the SIAM
  row and ours show a different pattern from the other rows.

* **Multi-HMR row.** The 82.8 / 77.6 / 89.0 configuration is the one tabulated
  in the SAT-HMR paper; we will cite that source and add Multi-HMR's best
  reported variant.

---

## 7. Baselines in Table 1 (066B)

The PDHuman numbers for SMPLer-X*, TokenHMR* and AiOS* (MPJPE 148.2 / 141.5 /
170.6) are not produced by us. They are BLADE's re-evaluation of those public
models, as the Table 1 footnote states, and they are poor because those models
were never trained on close-range data such as PDHuman. They do not drive our
claims: every gain reported in the paper is measured against BLADE and Zolly,
the strongest close-range-trained methods. The caption will say this explicitly.

---

## 8. Related work and novelty (BBAA, 3A90, 04A7)

We will add and position against probabilistic and multi-hypothesis human mesh
and pose recovery: ProHMR (Kolotouros et al., ICCV 2021), 3D Multi-bodies
(Biggs et al., NeurIPS 2020), MDN hypotheses (Li & Lee, CVPR 2019), HuManiFlow
(Sengupta et al., CVPR 2023), ScoreHypo (Xu et al., CVPR 2024), and Kendall &
Gal (NeurIPS 2017) for the heteroscedastic NLL. These works model distributions
over full pose and shape and rank or aggregate samples. U-HYDRA differs in
placing hypotheses along a single variable, root depth, with a per-person
learned spread, and in selecting by full-perspective silhouette alignment rather
than a learned ranker; this restriction is what makes K = 5 sufficient and the
cost independent of pose dimensionality (Table 3).

---

## 9. Minor points (BBAA)

* Eq. 3 will be split into k*_train and k*_test.
* Non-selected hypotheses receive no reconstruction gradient; collapse is
  prevented because L_depth is applied to every instance and anchors μ, σ
  (Sec. 2.3). The σ-spread statistics in Section 4 above will show empirically
  that σ does not collapse.
* Grammar in the Implementation paragraph and "Prior works … regresses" will be
  corrected; Fig. 2 will be enlarged; BLADE will be cited as CVPR 2025; Table 3
  will state the backbone (HRNet-W48).

---

*All "pending" entries will be filled from the commands shown, using the
released checkpoint, and reported in the camera-ready version. This page will
be updated as results are produced.*
