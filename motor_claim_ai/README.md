# The Ninety-Second Claim — Motor Damage Triage from Photographs

An MBA project application: a Flask web app that shows how computer vision can read
claimant phone photos of a damaged vehicle, estimate damage severity, and recommend
one of three claim tracks within 90 seconds:

| Track | When it fits |
|---|---|
| **Fast-track settlement** | Small, clearly visible damage, paid from photos |
| **Assessor visit** | Moderate or unclear damage, possible hidden damage, or the model is unsure |
| **Total-loss review** | Repair cost close to or above the vehicle's value |

It implements the study design of *The Ninety-Second Claim: Motor Damage Triage from
Photographs* (literature survey, Dec 2026): a CNN compared against a logistic-regression
colour/edge baseline inside one routing pipeline, judged on business outcomes as well as on accuracy.

---

## What is real and what is simulated

Every number in the app carries one of four labels.

| Label | Meaning |
|---|---|
| **Measured** | Real trained models evaluated on held-out real photos |
| **Synthetic** | Real trained models run on *simulated* claims. No public dataset links photos to claim outcomes (the paper's gap 1). |
| **Assumption** | Business inputs the presenter can edit: costs, volumes, cycle days |
| **Rule-based** | Transparent rules, not learned: hidden-damage signal, illustrative repair-cost bands |

* **Photos.** Roboflow *Car Damage Severity Assessment* v4 (CC BY 4.0), 4,352 images labelled
  minor / moderate / severe. The export holds 3 rotated copies of every training photo, so
  `training/prepare_data.py` groups copies and near-duplicates (perceptual hash) and re-splits
  **1,605 distinct photos** 70/15/15 with no photo shared across splits.
* **What the image models predict.** Severity only. The dataset has no damage-category,
  component, bounding-box or "no damage" labels, so those outputs are either
  *claimant-reported* or a Grad-CAM *attention region*, and the UI labels them that way. A
  detector (e.g. trained on CarDD or VehiDE) can be plugged into `models/damage_detection.py`.
* **Claims.** `training/generate_claims.py` simulates 10,000 claims. Each claim's correct track
  is set exactly as in the paper (§6.1), from a *final* cost that includes hidden damage
  not visible at first notice.
* **Model C (ViT / vision-language models)** was not trained: there was no GPU, and the weight
  hosts were unreachable. No performance numbers are shown for it. Real results can be added
  from the Model Screening page.

## Results (held-out test set)

**Image severity model** (3 classes, real photos, test n = 242, de-duplicated split; CNNs temperature-scaled on validation)

| Model | Val macro-F1 | Test accuracy | Test macro-F1 | Test QWK | Test ECE | CPU latency / image | Size |
|---|---|---|---|---|---|---|---|
| A · Logistic Regression (54 hand-crafted features) | 0.504 | 0.517 | 0.515 | 0.430 | 0.096 | 30 ms | <1 MB |
| A · Random Forest (54 hand-crafted features) | 0.533 | 0.521 | 0.521 | 0.448 | 0.060 | 30 ms | 31 MB |
| B · MobileNetV2 | 0.639 | 0.587 | 0.588 | 0.586 | 0.051 | 161 ms | 10 MB |
| B · EfficientNet-B0 | 0.652 | 0.636 | 0.639 | 0.635 | 0.039 | 301 ms | 17 MB |
| B · ResNet-50 **(deployed)** | 0.662 | 0.587 | 0.590 | 0.575 | 0.073 | 291 ms | 95 MB |
| B · ConvNeXt-Tiny | 0.648 | 0.607 | 0.606 | 0.652 | 0.015 | 724 ms | 112 MB |
| C · ViT / vision-language model | – | – | – | – | – | – | – |

Model C was **not trained** (no GPU, no model-hub access in the build environment); it carries no numbers. Add real results through *AI Model Screening → Replace or add evaluation results* (`artifacts/metrics_overrides.json`).

ResNet-50 was deployed because it had the best **validation** macro-F1 (and validation QWK / log-loss). On the test set EfficientNet-B0 generalises better (0.64 vs 0.59). With ~240 validation photos, model selection is noisy; the app shows this openly instead of re-picking on the test set.

**Claim-routing model** (synthetic claims built from real image-model outputs, test n = 2,500)

| Model | Accuracy | Macro-F1 | QWK | ECE | Total-loss recall | Dangerous-error rate |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.715 | 0.713 | 0.693 | 0.025 | 0.694 | 0.120 |
| Random Forest | 0.713 | 0.713 | 0.703 | 0.027 | 0.702 | 0.106 |
| XGBoost **(deployed)** | 0.716 | 0.715 | 0.700 | 0.043 | 0.696 | 0.107 |

**End-to-end replay** (paper §6.5; leakage uses the cost table C(t,k) and cycle time uses assumed days per track — both assumptions in `config.py`)

| Scenario | Routing accuracy | Total-loss recall | Dangerous errors | Auto-decided | Fast-track share | Leakage / claim | Cycle time |
|---|---|---|---|---|---|---|---|
| Current practice (every claim surveyed) | 41.8% | 0.0% | 0.0% | 0% | 0% | ₹3,045 | 16.1 d |
| Colour/edge baseline + routing | 55.3% | 55.5% | 1.9% | 81% | 11% | ₹2,579 | 15.8 d |
| CNN + routing | 60.7% | 63.1% | 3.5% | 85% | 18% | ₹2,543 | 14.9 d |
| CNN + routing + deferral **(proposed)** | 60.5% | 59.7% | 3.5% | 73% | 18% | ₹2,544 | 14.8 d |
| Oracle severity (upper bound) | 71.9% | 79.0% | 4.9% | 90% | 29% | ₹2,152 | 13.3 d |

Paired bootstrap (1,000 resamples) and McNemar test:

- Leakage per claim, CNN − baseline: −₹36 [95% CI −₹194 to +₹119] — **not significant**; the better image model does not measurably reduce leakage on its own.
- Leakage per claim, CNN + deferral − current practice: −₹501 [95% CI −₹690 to −₹310].
- Leakage per claim, deferral − no deferral: +₹1 [95% CI −₹34 to +₹35] — deferral sends 12% more claims to a person but, in this replay, did not measurably change leakage or the dangerous-error rate (3.5% both); its value is putting a person on the uncertain cases, which a production trial must still demonstrate. It also lowers total-loss recall, because deferred claims go to an assessor first.
- Cycle time, CNN + deferral − current practice: −1.32 d [95% CI −1.60 to −1.03].
- Routing correctness, CNN vs baseline (McNemar): b = 312, c = 178, χ² = 36.1, p = 1.9e-09.
- End-to-end latency through the live pipeline (quality check → CNN → Grad-CAM → routing → decision, 2-3 photos, CPU): p50 1.85 s, p95 2.09 s — inside the 90-second target.

The replay results come from `training/evaluate_pipeline.py`: synthetic test claims, each given
2–4 *real* test photos of matching severity, so the image model's real errors flow through to routing.

## Install and run

Needs **Python 3.12 or 3.13** (64-bit).

macOS / Linux:

```bash
cd motor_claim_ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py                                          # open http://localhost:5000
```

Windows (Command Prompt, from the `motor_claim_ai` folder):

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

`py --list` shows the Python versions installed; if 3.12 or 3.13 is missing, install it from
python.org (tick "Add python.exe to PATH"). After the first setup, only
`.venv\Scripts\activate` and `python app.py` are needed. In PowerShell, activate with
`.venv\Scripts\Activate.ps1` (if scripts are blocked, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once).

On first start the app downloads the frozen ImageNet backbone weights from Keras (one time,
about 20–100 MB) and attaches the trained severity head from `artifacts/cnn_head_*.npz`.
All other trained models (baselines, routing models) are already in `artifacts/`.

Run the tests with `pytest -q`.

### Retrain everything (about 40 minutes on a 4-core CPU)

The dataset folders `train/`, `valid/` and `test/` sit in the parent directory.

```bash
cd training
python prepare_data.py        # de-duplicate + leakage-free split  -> data/splits.csv
python train_baseline.py      # Model A: features + LR / RF        -> metrics_baseline.json
python train_cnn.py           # Model B: 4 backbones                -> metrics_cnn.json, cnn_*.keras
python export_heads.py        # small head files for the repo
python generate_claims.py     # synthetic claims                    -> data/sample_claims.csv
python train_routing.py       # LR / RF / XGBoost routing           -> metrics_routing.json
python build_assets.py        # re-used-photo hash library + sample photos
python evaluate_pipeline.py   # paper §6.5 replay, stats, fairness, p95 latency
```

## Presenting

Ten sections follow the five acts: business problem → AI solution → live product →
explainability and trust → business decision. The sections are split into 34 slides, and each
slide fits on one laptop screen (1366×768 or larger) without scrolling. The dots in the top bar
show where you are within a section; a slide can be linked directly, e.g. `/xai#7`.

| Key | Action |
|---|---|
| `P` | Presentation mode (full screen, large type, sidebar hidden). Stays full screen between sections. |
| `→` / `←`, `PgDn` / `PgUp` | Next / previous slide (works with a presentation clicker) |
| `Home` / `End` | First / last slide |
| `1`–`9`, `0` | Jump to the first slide of a section |
| `T` | Dark / light theme |
| `S` | Collapse sidebar |
| `Esc` | Leave presentation mode |
| `?` | Shortcut help |

Suggested live demo:

1. **Live AI Demonstration:** pick two *moderate* sample photos and press **Assess claim**.
2. Press **Explain in XAI Studio** on a photo, then compare Grad-CAM with Partition SHAP.
3. **What-if:** use the "₹35k / ₹5L car → ₹2.5L / ₹3L car" example.
4. **Confidence:** drag the threshold and watch automation and errors trade off.
5. **Business Impact:** press **Use replay rates**, then show the sensitivity chart.

## Architecture

```
app.py                      Flask pages + REST API (/api/assess, /api/xai/*, /api/roi, ...)
config.py                   thresholds, cost table C(t,k), cycle days  (ASSUMPTIONS, editable)
pipeline.py                 end-to-end assess(): quality -> CNN -> aggregate -> routing -> decision
models/
  severity_classifier.py    CNN (temperature-calibrated) + baseline inference
  damage_detection.py       region / category / component (honest about missing labels)
  claim_routing.py          routing model features + inference
  model_loader.py           model registry, metrics, rebuild-from-head
  preprocess_layers.py      serialisable preprocessing layer
explainability/
  gradcam.py                Grad-CAM (model-specific)
  integrated_gradients.py   IG in TensorFlow (Captum is PyTorch-only)
  shap_explainer.py         TreeExplainer / LinearExplainer / KernelExplainer / Partition (image) / GradientExplainer
  lime_explainer.py         LIME image + tabular
  counterfactual.py         model-based what-if + nearest decision flips
business/
  decision_engine.py        expected-cost routing, deferral, 6 escalation rules, photo aggregation
  roi_calculator.py         ROI / payback / sensitivity / scenarios (processing and leakage modelled separately)
  tradeoff_analysis.py      weighted scorecard with a minimum-performance gate
utils/                      image I/O, quality + re-used-photo checks, hand-crafted features
training/                   every script needed to reproduce the artifacts
templates/, static/         single-page shell (10 sections), vendored Bootstrap / Chart.js / Inter (works offline)
tests/                      unit tests for decision logic, ROI, SHAP additivity, validation
```

The decision rule (paper §5.2) is

    t̂(x) = argmin_t Σ_k p(k | x) · C(t, k)

followed by the escalation rules: low confidence, hidden damage, airbag deployed, suspected
re-used photo, failed quality check, high value, or photos that disagree. Unsure or risky
claims never reach the fast track.

## Explainability: methods and models

| Model | Methods | Notes |
|---|---|---|
| Severity CNN | Grad-CAM, Integrated Gradients, Gradient SHAP, Partition SHAP, LIME | `shap.DeepExplainer` does not support Keras 3, so the SHAP-family `GradientExplainer` (expected gradients) is used instead. The UI says so. |
| Image baseline (LR) | LinearExplainer | Explains global photo statistics, not locations |
| Routing XGBoost / RF | TreeSHAP, KernelSHAP, LIME, PDP / ICE, permutation importance | |
| Routing LR | LinearExplainer, KernelSHAP, LIME | |

Incompatible model–method pairs are disabled in the Explainability Lab.

## Limitations

* The image data is web and dealer photos, not real claimant photos (paper gap 3), and it
  covers cars only (gap 4).
* Routing models, leakage and cycle-time results rest on simulated claims and an assumed cost
  table. They show how the method behaves, not what an insurer would save. Validating them
  needs closed claims from a partner insurer, then a shadow-mode trial (paper §6.6).
* In the generated claims, repair estimate, hidden-damage risk and severity score are linked by
  the pipeline's rules. If the what-if sliders set them independently (say, a severe score with
  low hidden-damage risk on a new car), the routing model is extrapolating, and its
  probabilities can look odd. That is a property of the synthetic data, worth showing, not a
  calibrated answer.
* The authenticity check covers re-used photos only. Detection of photos of screens (moiré) and
  of AI-edited images is not implemented.
* Explanations are evidence, not proof of the model's reasoning.

AI recommendations are **not** insurance settlement decisions.
