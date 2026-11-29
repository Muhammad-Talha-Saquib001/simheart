# SimHeart: Physics-Informed GAN for Synthetic Arrhythmia ECG Generation

**Technical report**

AI4009 – Generative AI (Fall 2026) · Section BCS-7A<br>
Instructor: Dr. Usman Ali<br>
FAST NUCES, Karachi Campus

| Team member | Student ID | Role |
|---|---|---|
| Muhammad Talha Saquib | 23K-0639 | Modelling, data pipeline and experiments |
| Ahsan Faizan | 23K-0615 | SimHeart console (user interface) |
| Moazzam Junaid | 23K-0630 | Medical review, report and presentation |

**GitHub repository:** <https://github.com/Muhammad-Talha-Saquib001/simheart>

**Date:** 29 November 2026

**Contents:** 1. Introduction · 2. Methods · 3. Results and interpretation · 4. Medical review · 5. Responsible AI and limitations · 6. Conclusion · 7. Contributions · References

## 1. Introduction

Deep learning heartbeat classifiers detect normal beats well but miss rare arrhythmias, because there are few examples to learn from. In the MIT-BIH Arrhythmia Database, supraventricular ectopic (S) and fusion (F) beats make up about 3% and 2% of all beats. Generative models can add training examples, but a plain GAN learns only from data and has no model of how a heart works.

SimHeart is a PyTorch implementation of SimGANs: a DCGAN whose generator loss includes an Euler loss from the ECGSYN heart model, an ordinary differential equation (ODE) model of the P, QRS and T waves. The project asks one main question: **do synthetic beats from the simulator-guided GAN (SimDCGAN) improve rare-class detection on patients the classifier has never seen, compared with no augmentation, simulator-only beats and a plain DCGAN?** [Golany et al., SimGANs](https://proceedings.mlr.press/v119/golany20a.html).

The proposal set four objectives:

1. Implement SimDCGAN in PyTorch and generate synthetic S, ventricular ectopic (V) and F beats from MIT-BIH.
2. Measure whether simulator guidance makes generated beats more realistic than an identical GAN without it, using fidelity metrics and physiological wave measurements.
3. Measure whether adding synthetic beats improves rare-class detection (precision, recall, F1) on unseen patients.
4. Assess responsible-use risks: memorisation of real beats, dataset bias and the limits of synthetic data in a clinical setting.

The proposal's optional extensions (patient calibration, what-if generation and an interactive demo) were also built, as the SimHeart console. Section 3 reports the core experiments first and the console afterwards.

## 2. Methods

The project uses MIT-BIH lead MLII sampled at 360 Hz. Each 216-sample window starts 200 ms before the annotated R peak. The DS1 records are split into 19 training and three validation records (118, 205 and 223). DS2 supplies 22 test records. Records 201 and 202 share a participant across training and test, so the results package also reports the sensitivity analysis excluding record 202. The project drops the Q group and excludes paced records from the split. [PhysioNet MIT-BIH database](https://physionet.org/content/mitdb/1.0.0/), [de Chazal et al., Table I and split description](https://citeseerx.ist.psu.edu/document?doi=1b6daa11728616118be91a3369c1c6ca3147115b&repid=rep1&type=pdf).

**Simulator and fitting.** ECGSYN models each P, Q, R, S and T wave with an amplitude, width and angular position, 15 parameters in all, and integrates the model with the Euler method so that gradients flow through it. A test checks the PyTorch simulator against the NeuroKit2 ECGSYN implementation (correlation above 0.98 for the reference parameters). For every training beat, gradient-based optimisation from five starting points finds the parameters that best reproduce it. The median training fit R² was 0.982 for S, 0.986 for V and 0.983 for F. The fit rejected 30 of 4,389 beats at R² below 0.8. [McSharry et al.](https://doi.org/10.1109/TBME.2003.808805), [Makowski et al., NeuroKit2](https://doi.org/10.3758/s13428-020-01516-y).

**Generators.** One GAN is trained per class. The generator maps 100 noise values through transposed convolutions with batch normalisation and ReLU to a 216-sample beat. The discriminator uses convolutions with batch normalisation and LeakyReLU 0.2. Training uses Adam at 0.0002, two generator updates per discriminator update and 5,000 iterations. The checkpoint with the lowest maximum mean discrepancy (MMD) against validation beats is kept. SimDCGAN adds the Euler loss to the generator: for each generated beat, the squared difference between the beat's sample-to-sample change and the change the ECGSYN equation predicts, using simulator parameters drawn from the class's fitted parameter sets. DCGAN and SimDCGAN are identical except for this term, so comparing them isolates the simulator's effect. [Radford et al., DCGAN](https://arxiv.org/abs/1511.06434).

**Classifier and protocol.** The classifier is the residual network of Kachuee et al. (2018), trained one-vs-rest for each rare class. Augmentation added 0.5×, 1× or 2× as many examples as the target class had in training, from four sources: the simulator, DCGAN, SimDCGAN and, as a control, repeated real beats. The learning rate and epoch counts were chosen by a rule fixed in advance that uses validation records only. Every setup was run with three seeds. The main comparison uses average precision (AP) on DS2, with paired 95% intervals from 2,000 bootstrap resamples of DS2 patients. [Kachuee et al.](https://doi.org/10.1109/ICHI.2018.00092).

**Measures.** The table maps each measure in the proposal's evaluation plan to the results.

| Category | Measure | Section |
|---|---|---|
| Utility | Per-class AP, precision at the paper's recall, F1 and precision–recall curves on DS2 | 3.3 |
| Utility | Train on synthetic, test on real (TSTR) | 3.4 |
| Fidelity | MMD, diversity, discriminative score, PCA and t-SNE | 3.1, 3.2 |
| Physiology | Euler residual, power above 40 Hz, NeuroKit2 wave intervals (approximating QRS width and QT) | 3.1, 3.2 |
| Privacy | Distance from each synthetic beat to its nearest training beat, near-copy rate | 3.1 |

### 2.1 Application workflows

| Workflow | Input | Output |
|---|---|---|
| Calibrate and simulate | A bundled MIT-BIH validation beat or a single-lead CSV with 216 amplitude samples at 360 Hz, aligned to the R peak at sample index 72 | A fitted ECGSYN waveform and a synthetic waveform computed after changing a fitted parameter |
| GAN generation | A selected class (S, V or F), a trained checkpoint and a random seed | New class-specific samples from DCGAN and SimDCGAN, displayed alongside real validation beats |

### 2.2 Deviations from SimGANs and the proposal, and reproducibility

| Area | SimHeart implementation |
|---|---|
| ECG scaling and integration | Beats are scaled to the authors’ intended simulator range of −0.01563 to 0.042557. The integration step is 1/216 of a cycle. Wave angles wrap across ±180°, and the baseline wander amplitude is 0.005 in simulator units. |
| Parameter fitting and sampling | The fitter keeps widths positive and wave positions ordered. It uses five starting points and excludes the last 50 ms of S windows from the training fit. The parameter sampler draws fitted vectors with 2% jitter instead of the paper's per-class Gaussian. The handoff reports that 89–91% of those samples passed its waveform plausibility checks, compared with 6–17% for independent Gaussian draws. Those percentages describe the project’s checks. |
| GAN architecture and loss | The generator has seven transposed convolution layers, following the authors' code; the paper's text says six. The Euler loss weight is 0.0047. In the documented V sweep, weight 1.0 produced generator collapse. |
| WGAN-GP fallback | The proposal planned a switch to WGAN-GP if the standard GAN did not converge. It was not adopted for the main study: V trained well, and on S and F the best checkpoint matched the real-data MMD reference although the discriminator overpowered the generator late in training. Both models share this handicap, so the comparison stays fair. A supplementary WGAN-GP study is reported in Section 3.6. |
| Classifier and evaluation | The classifier uses 216 samples at 360 Hz (Kachuee et al.: 187 samples at 125 Hz). The main experiment tests three augmentation amounts (the paper tests seven) on DS2 and reserves the whole-database protocol for comparison with the paper. |
| Tools | Python 3.14 instead of 3.11. The interactive demo is a React console with a FastAPI server instead of Streamlit or Gradio, because the simulator and fitting run in the browser. Experiments run as scripts; a walkthrough notebook shows the main steps. |

The original training run used Python 3.14. A second, independent installation used Python 3.12 and the exported checkpoints. The repeatability study reproduced DS2 AP exactly for 114 of 126 classifier fine-tunings. The 12 differences were all in S at 2× augmentation. A follow-up investigation observed variation of up to about 0.016 AP.

The merged console combines UI revision `4bfe050` with browser-local CSV import. The production build and the frontend tests passed, as did all Python tests, including dataset and API checks. With FastAPI and the six-model bundle running, a browser check verified all four modules, bundled and imported calibration, and resampling for S, V and F. [SimHeart UI revision](https://github.com/Muhammad-Talha-Saquib001/simheart/commit/4bfe050ed72e24672f63bbe75b19f2b5675f7bf3).

The project is an independent implementation. The reference implementation informed cited constants and layer settings. The evaluation applied the same near-copy check to simulator beats because their fitted parameters came from real beats. The exported weights and downloaded dataset are stored outside the tracked files. [Golany et al., SimGANs](https://proceedings.mlr.press/v119/golany20a.html).

## 3. Results and interpretation

All values in Sections 3.1–3.6 come from the SimHeart experiment results package (`outputs/report/results.md`, made by `scripts/reproduce_results.py`). Values are the mean ± standard deviation over three generator seeds unless stated.

### 3.1 Fidelity, physiology and privacy

Each source supplied 2,000 beats per class, scored against real validation beats from other patients. The *real* row is a reference: real training beats scored the same way.

| Class | Source | MMD ↓ | Diversity (1 = real) | Euler residual ↓ | Power above 40 Hz ↓ | Near-copy rate |
|---|---|---|---|---|---|---|
| S | real | 0.117 | 1.52 | 7.56 | 0.0087 | 0 |
| S | simulator | 0.115 ± 0.003 | 1.57 ± 0.04 | 0.94 ± 0.01 | 0.0028 | 0.004 |
| S | DCGAN | 0.109 ± 0.006 | 1.51 ± 0.07 | 15.73 ± 3.12 | 0.0149 ± 0.0018 | 0 |
| S | SimDCGAN | 0.115 ± 0.009 | 1.44 ± 0.06 | 14.60 ± 3.00 | 0.0133 ± 0.0020 | 0 |
| V | real | 0.129 | 1.07 | 5.57 | 0.0011 | 0 |
| V | simulator | 0.132 ± 0.005 | 1.11 ± 0.00 | 2.46 ± 0.06 | 0.0006 | 0 |
| V | DCGAN | 0.124 ± 0.009 | 1.06 ± 0.02 | 7.42 ± 0.44 | 0.0019 ± 0.0003 | 0 |
| V | SimDCGAN | 0.311 ± 0.277 | 0.72 ± 0.51 | 347.88 ± 480.85 | 0.3014 ± 0.4246 | 0 |
| F | real | 0.087 | 0.88 | 3.26 | 0.0021 | 0 |
| F | simulator | 0.103 ± 0.002 | 0.87 ± 0.02 | 1.08 ± 0.01 | 0.0020 | 0.001 |
| F | DCGAN | 0.105 ± 0.015 | 0.97 ± 0.13 | 18.05 ± 6.94 | 0.0099 ± 0.0034 | 0 |
| F | SimDCGAN | 0.131 ± 0.066 | 0.77 ± 0.04 | 7.37 ± 2.99 | 0.0041 ± 0.0021 | 0 |

![Real validation V beats next to simulator, DCGAN and SimDCGAN beats](figures/generators-ventricular.png)

*Figure 1. Real validation V beats next to synthetic V beats from the simulator, DCGAN and SimDCGAN (seed 0). The shaded band is the 10–90% range of the real beats. Amplitude is in simulator units.*

**Interpretation.** All generators are close to the real-data reference on MMD and diversity; the differences between them are small next to the gap between training and validation patients. On the small classes the Euler loss does what it is meant to do. SimDCGAN beats are smoother than DCGAN beats in every seed (power above 40 Hz: S 0.013 against 0.015, F 0.004 against 0.010) and follow the heart model more closely (Euler residual F 7.4 against 18.0 in 3/3 seeds; S 14.6 against 15.7 in 2/3). The cost is slightly higher MMD on S and F. The V means are dominated by one failed run (SimDCGAN seed 2, Section 3.6); the other two V SimDCGAN seeds have the lowest MMD of any V generator. **Privacy:** neither GAN produced near-copies of training beats (near-copy rate 0%; at most 0.4% for the simulator). Generated beats lie closer to the training beats (median distance 1.0–1.2) than other patients' real beats do (1.6–2.7), which is expected from a model of those patients and is not memorisation.

### 3.2 Measures from the proposal: discriminative score, wave intervals and embeddings

Three further measures planned in the proposal were run on the saved synthetic sets, each against the real training beats of the same class over three generator seeds.

- **Discriminative score.** A ResNet trained to tell real from synthetic beats separated every source almost perfectly: AUC 0.97–1.00 for the simulator, DCGAN and SimDCGAN alike. Two disjoint halves of real beats stayed at chance (AUC 0.47–0.58), so no generator was indistinguishable from real data, and this measure did not rank the generators.
- **Wave intervals.** These used NeuroKit2 wave detection; the values are peak-based times, shorter than clinical QRS and QT. On F, SimDCGAN was close to real (Q–S 219–236 ms against 233 ms; Q to T offset 378–411 ms against 408 ms), while DCGAN varied widely between seeds (Q–S 83–225 ms). On S, the simulator was closest to real, and both GANs gave a shorter Q–S. On V, the detector found the waves in only 71% of real beats, so V intervals are not reliable.
- **PCA and t-SNE.** These showed SimDCGAN beats lying along the real ones for F, while DCGAN beats formed separate clusters. On S and V, both GANs formed clusters that no real beat reached.

### 3.3 Detection on unseen patients (DS2)

The four setups from the proposal, at 1× augmentation. AP is the main measure; precision is read at the paper's recall for each class (S 0.41, V 0.91, F 0.60).

| Class | Setup | Test AP | Precision at paper recall | F1 |
|---|---|---|---|---|
| S | real only | 0.067 ± 0.029 | 0.082 ± 0.039 | 0.093 ± 0.031 |
| S | + simulator | 0.053 ± 0.032 | 0.073 ± 0.044 | 0.079 ± 0.036 |
| S | + DCGAN | 0.078 ± 0.045 | 0.075 ± 0.031 | 0.073 ± 0.030 |
| S | + SimDCGAN | 0.050 ± 0.025 | 0.057 ± 0.020 | 0.077 ± 0.041 |
| V | real only | 0.899 ± 0.006 | 0.503 ± 0.148 | 0.713 ± 0.092 |
| V | + simulator | 0.896 ± 0.016 | 0.548 ± 0.220 | 0.762 ± 0.094 |
| V | + DCGAN | 0.872 ± 0.038 | 0.410 ± 0.112 | 0.686 ± 0.069 |
| V | + SimDCGAN | 0.908 ± 0.027 | 0.610 ± 0.147 | 0.745 ± 0.082 |
| F | real only | 0.007 ± 0.001 | 0.009 ± 0.001 | 0.001 ± 0.001 |
| F | + simulator | 0.007 ± 0.001 | 0.009 ± 0.001 | 0.003 ± 0.002 |
| F | + DCGAN | 0.007 ± 0.000 | 0.009 ± 0.001 | 0.000 ± 0.000 |
| F | + SimDCGAN | 0.006 ± 0.001 | 0.008 ± 0.001 | 0.000 ± 0.000 |

![Precision–recall curves for V on DS2](figures/ventricular-precision-recall.png)

*Figure 2. V precision–recall curves on DS2 for each setup at 1×, averaged over seeds.*

The reported intervals for differences are paired 95% intervals based on 2,000 resamples of DS2 patients.

| Comparison | Estimate | Interpretation |
|---|---:|---|
| V real-only test AP | 0.899 [0.714, 0.973] | Test-patient composition introduces much more variation than the seed spread of ±0.006 AP. |
| V at 1×, SimDCGAN minus DCGAN | +0.036 [−0.001, +0.090] | The main estimate favors SimDCGAN, with an interval that includes zero. |
| V at 1×, SimDCGAN minus real-only | +0.009 [−0.007, +0.055] | The data leave the augmentation gain over real-only training uncertain. |
| V at 1×, supplementary 10 generators per model, SimDCGAN minus DCGAN | +0.029 [+0.004, +0.079] | The relative advantage held in this supplement. The failure analysis showed that the advantage depended on which generators were included. |
| V at 1×, warm-up SimDCGAN minus real-only | −0.038 [−0.093, −0.011] | More reliable generator training did not carry over to higher test AP in this experiment. |

![Ventricular test AP differences with patient-bootstrap intervals](figures/ventricular-bootstrap.png)

*Figure 3. Paired ventricular average precision differences on DS2. The red intervals mark the two primary comparisons.*

**Interpretation.** *V*, the only class the classifier detects on new patients: SimDCGAN was the only setup whose mean AP was above real-only training at every amount (0.5×, 1× and 2×), and it beat DCGAN at the same amount in all nine paired comparisons. Its gain over real-only training was small (+0.005 to +0.013 AP) and its interval includes zero, so the clearer effect is that DCGAN beats (−0.02 to −0.03 AP) and repeated real beats lowered AP while SimDCGAN beats did not. At the paper's recall, precision rose from 0.50 to 0.61 with SimDCGAN against 0.41 with DCGAN, with large spread. *S and F* stayed at or near chance in every setup (S prevalence in DS2 3.7%, F 0.8%), so augmentation could not help. S beats are recognised clinically by their early timing, which a single-beat classifier does not see (Section 4.2). F training beats come 90% from one patient (record 208) and F test beats 93% from another (record 213), so beat shapes learned from one patient did not transfer.

### 3.4 Train on synthetic, test on real

A classifier was trained with synthetic positives only (real beats of the other classes) and tested on real DS2 beats.

| Class | Synthetic positives from | Test AP | F1 |
|---|---|---|---|
| S | simulator / DCGAN / SimDCGAN | 0.057 / 0.078 / 0.067 | 0.082 / 0.131 / 0.078 |
| V | simulator / DCGAN / SimDCGAN | 0.753 ± 0.166 / 0.833 ± 0.077 / 0.640 ± 0.395 | 0.653 / 0.761 / 0.606 |
| F | simulator / DCGAN / SimDCGAN | 0.012 / 0.010 / 0.012 | 0.016 / 0.016 / 0.017 |

**Interpretation.** Trained on synthetic V beats alone, the classifier still found real V beats in new patients. The two working SimDCGAN seeds gave the best results (AP 0.91 and 0.93, close to the 0.90 of training on real beats), against 0.73–0.90 for DCGAN and 0.52–0.88 for the simulator. The failed SimDCGAN seed gave AP 0.08, which explains the large spread. When training succeeds, SimDCGAN beats carry the most useful V information. S and F were at chance, as in Section 3.3.

### 3.5 Comparison with the SimGANs paper

The paper's Table 1 trains on DS1 and evaluates on the whole MIT-BIH database, training patients included. Repeating that protocol, the V ordering matched the paper at recall 0.91: precision was 0.63 for SimDCGAN and 0.59 for DCGAN, compared with 0.84 and 0.72 in the paper. The S and F values did not reproduce.

| Class | Recall | Paper: DCGAN / SimDCGAN precision | Ours, whole database (1×) | Ours, DS2 only (1×) |
|---|---|---|---|---|
| S | 0.41 | 0.58 / 0.80 | 0.09 / 0.06 | 0.07 / 0.06 |
| V | 0.91 | 0.72 / 0.84 | 0.59 / 0.63 | 0.41 / 0.61 |
| F | 0.60 | 0.20 / 0.40 | 0.02 / 0.02 | 0.01 / 0.01 |

On the training patients, precision was 0.97–0.98 for V and F and 0.82–0.94 for S, above the paper's values, and every setup looked alike. On unseen patients it fell to near chance for S and F. A whole-database number therefore depends mostly on the mix of seen and unseen beats. The paper's S and F values lie between our seen and unseen results, which would fit an evaluation in which most beats come from patients seen during training; the paper does not give enough detail to check this, so it remains a hypothesis. [Golany et al., SimGANs Table 1](https://proceedings.mlr.press/v119/golany20a.html).

### 3.6 Supplementary studies

These studies were added after the main results. Each design was written down before it was run.

- **Training reliability (V, 10 seeds per model).** SimDCGAN without warm-up failed in 6 of 10 runs, against 0 of 10 for DCGAN. Raising the Euler weight linearly over the first 1,000 iterations (a warm-up) removed the failures (0 of 10) at no measurable cost in MMD.
- **Warm-up generators as augmentation.** More reliable SimDCGAN training lowered V AP against real-only training (−0.038 [−0.093, −0.011]).
- **Ten generators per model (V).** SimDCGAN stayed above DCGAN (+0.029 [+0.004, +0.079]), but most of its edge came from failed generators, whose noise-like beats did no harm. Realistic synthetic beats tended to lower AP slightly.
- **Euler-loss ablation (V).** Weights of ¼× and 4×, best-of-16 parameter pairing and the paper's Gaussian sampler moved the Euler residual in the expected direction, but every variant stayed within 0.01 AP of the reference.
- **Stabilising S and F.** Spectral normalisation with label smoothing in the discriminator removed its advantage, but all 12 generators collapsed.
- **WGAN-GP for S and F.** The proposal's fallback for unstable training (Wasserstein loss with gradient penalty; 12 runs, 3 seeds) removed the collapse seen above: no run failed. Only SimDCGAN on F met the success rule fixed before the runs: MMD fell from 0.131 to 0.089 and the Euler residual from 7.4 to 3.7, although MMD was lower in only one of three paired seeds. DCGAN became worse on both classes. On F, its beats ended in an abrupt jagged segment that the SimDCGAN runs avoided, most likely because the Euler loss penalises such jumps. These generators were not tested as augmentation, because S and F detection is at chance. [Gulrajani et al., WGAN-GP](https://arxiv.org/abs/1704.00028).
- **Beat timing as classifier input.** Following the rhythm observation in Section 4.2, the real-only classifier was retrained with two timing features per beat: the time since the previous beat, and that time relative to the local rhythm. S AP rose from 0.067 to 0.110 (+0.043 [−0.005, +0.140], higher in 2 of 3 seeds) and S F1 from 0.093 to 0.184. The interval includes zero, but the gain is larger than any synthetic-beat setup gave S. V AP barely changed (−0.012 [−0.049, +0.010]) and F was unchanged.

### 3.7 The SimHeart console: calibration and simulation

The calibration run in the updated UI used the first V beat in the default batch, from MIT-BIH record **223**. After 300 fit steps, the browser and the independent Python check both reported **R² = 0.9254** to four decimal places. Applying **Wide QRS** multiplied the fitted Q, R and S width parameters by 1.6. The displayed model QRS estimate rose from **128 ms to 154 ms**. **Clear** restored the original fitted trace and the 128 ms estimate.

![SimHeart comparing a MIT-BIH beat, the fitted beat and the Wide QRS simulation](figures/wide-qrs-what-if.png)

*Figure 4. The console overlays the record 223 input beat, fitted beat and Wide QRS simulation. Amplitude is displayed in simulator units.*

In the merged console, the browser fit for `synthetic-test-beat.csv` returned **R² = 0.9878**. **T wave ×2** changed the simulated trace while the displayed PR, QRS and QT estimates stayed at 76, 93 and 326 ms. **Clear** restored the fitted trace. The fixture contained 216 aligned synthetic samples. The browser scales and fits imported beats locally. It warns when it detects a possible alignment issue and still allows fitting.

### 3.8 The SimHeart console: live generation

For each class, **Generate** used the default checkpoint and a batch size of 32. The initial view used random state 0. One **Resample** used random state 1. Both GANs returned 32 finite, 216-sample beats on each draw, and the generated beat sets changed. The real comparison returned 32 distinct sampled entries for S and V and all 25 available entries for F. Resampling changed the real sets for S and V. The F comparison used the same 25 real entries in both draws.

| Class and draw | MMD² vs real | Diversity (10⁻³) | Power above 40 Hz |
|---|---|---|---|
| S, initial | 0.1516 / 0.1269 | 193.27 / 250.89 | 1.62% / 0.86% |
| S, resample | 0.0920 / 0.1298 | 200.87 / 174.70 | 1.50% / 1.06% |
| V, initial | 0.1790 / 0.1766 | 229.18 / 233.46 | 0.16% / 0.09% |
| V, resample | 0.0441 / 0.0172 | 286.09 / 295.02 | 0.13% / 0.12% |
| F, initial | 0.0855 / 0.0509 | 122.38 / 119.93 | 0.48% / 0.21% |
| F, resample | 0.0882 / 0.0636 | 118.80 / 119.27 | 0.51% / 0.19% |

Each pair is **DCGAN / SimDCGAN**. Checkpoint seeds were 2 / 1 for S, 1 / 1 for V and 2 / 0 for F. UI revision `4bfe050` reproduced all six rows at the displayed precision. MMD² is the console’s estimate of distribution difference from the real batch. Diversity is the mean distance between beats in a batch, expressed in thousandths. Power above 40 Hz is the median share of each beat’s power above that frequency.

**Interpretation.** SimDCGAN had less high-frequency power in each of these six paired batches. Its MMD² was lower in both V draws, both F draws and the first S draw. In the second S draw, DCGAN had the lower MMD². Diversity was higher for SimDCGAN in four of the six comparisons. These results describe the sampled batches and default checkpoints and agree with the offline measures in Section 3.1.

The prepared dataset contains **389 training, 25 validation and 388 test F beats**. Record 208 contributes 372 of the extracted training F beats, and record 213 contributes 362 of the extracted test F beats. PhysioNet lists 373 raw fusion annotations for record 208 and 362 for record 213. The extracted counts describe the beat windows retained for modeling. [PhysioNet records directory](https://physionet.org/files/mitdb/1.0.0/mitdbdir/records.htm).

## 4. Medical review

The project uses the AAMI groupings N = N/L/R/e/j, S = A/a/J/S, V = V/E and F = F. The excluded Q group contains /, f and Q. The AAMI N group includes bundle branch block annotations. [de Chazal et al., Table I](https://citeseerx.ist.psu.edu/document?doi=1b6daa11728616118be91a3369c1c6ca3147115b&repid=rep1&type=pdf), [PhysioNet annotation reference](https://physionet.org/static/lightwave/doc/annotations.html).

For adult clinical context, complete RBBB criteria include a QRS duration of at least 120 ms together with characteristic lead morphology. The AHA/ACCF/HRS guidance gives practical limits for prolonged rate-adjusted QT of 450 ms in adult men and 460 ms in adult women. These are general reference points. The class labels define beat type rather than a QRS/QT threshold, and the console's model-derived intervals are illustrative. QT assessment requires the end of the T wave and rate context. A 0.6 s single-lead crop can cut off repolarization and does not reliably provide the surrounding RR interval. The displayed normalized amplitude uses simulator units. [AHA/ACCF/HRS ECG interpretation Part III](https://www.ahajournals.org/doi/10.1161/CIRCULATIONAHA.108.191095), [Part IV](https://www.jacc.org/doi/10.1016/j.jacc.2008.12.014).

PhysioNet documents 2,166 RBBB annotations and 16 PVCs in record 118. The extraction retained 2,165 beats in group N and 16 in group V for that record. The results package reports that this record dominated the pooled validation AP during classifier tuning. The classifier uses one beat window at a time and has no explicit preceding RR interval feature. The real-only DS2 AP estimates were 0.067 for S and 0.007 for F. The study did not isolate the causes of these scores. [PhysioNet record 118](https://physionet.org/files/mitdb/1.0.0/mitdbdir/records.htm), [de Chazal et al., morphology and interval features](https://pubmed.ncbi.nlm.nih.gov/15248536/).

At a fixed recall, higher precision means a greater share of flagged beats are true positives on the evaluation set. The study measured beat-level performance on MIT-BIH. It did not measure patient-level screening performance or clinical review workload.

### 4.1 Waveform observations

The figure review covered the S, V and F generator comparisons and fit panels, the development V checkpoints for both GANs, the S SimDCGAN development checkpoint, and the documented failed V SimDCGAN checkpoint. The comparisons use the original handoff figures and their plotted real validation bands.

| Class | Findings in the displayed examples |
|---|---|
| S, supraventricular ectopic | The GAN panels preserve a sharp central complex in many traces. Some samples have large or jagged late deflections outside the central real validation band. A few development traces show a second sharp excursion near 400 ms. A single crop leaves the origin of that excursion undetermined. |
| V, ventricular ectopic | The working checkpoint panels show a prominent central complex across a range of shapes. In both GAN development plots, the median after the main complex differs from the real median. The failed SimDCGAN seed 2 shows repeated small oscillations and lacks the prominent complex visible near 0 ms in the real reference. |
| F, fusion | The generated sets show closely grouped sharp peaks. Some DCGAN traces have conspicuously jagged segments or large late excursions. The examples show limited shape variation, and an isolated scaled waveform cannot establish whether a complex arose from fusion. |

### 4.2 Rhythm context and clinical interpretation

In the 16 DS2 records containing both S and N beats with an available preceding interval, the median time since the preceding annotated beat was **722.2 ms for S** (1,837 beats) and **802.8 ms for N** (31,287 beats). The record-level S median was shorter in **15 of 16** records. This descriptive check used the retained beat windows and the preceding recognized beat annotation in the same record. The classifier receives a single window without that preceding interval as an explicit feature. The comparison measures available timing information. A follow-up that gave the classifier this timing is reported in Section 3.6. [de Chazal et al., morphology and interval features](https://pubmed.ncbi.nlm.nih.gov/15248536/).

For record 118, the results package identifies RBBB as the dominant beat type and reports lower pooled V precision in validation than on DS2 under the paper’s fixed-recall protocol. Wide complexes can occur with either ventricular origin or abnormal conduction of a supraventricular impulse. That overlap gives clinical context for the reported confusion. The analysis does not establish that width caused a particular prediction. [PhysioNet record 118](https://physionet.org/files/mitdb/1.0.0/mitdbdir/records.htm), [ACC/AHA/HRS guidance on wide-complex rhythms](https://www.hrsonline.org/wp-content/uploads/2025/02/2015-Guideline-for-the-Management-of-Patients-With-SVT.pdf).

The adult QRS and rate-adjusted QT values in Medical review are clinical reference points. This study’s short single-lead windows and annotations do not establish separate QRS or QT reference ranges for S, V and F. The plot review flags shapes for inspection and leaves individual-beat clinical classification unverified.

## 5. Responsible AI and limitations

**Privacy and memorisation.** The offline nearest-neighbor evaluation measured a zero near-copy rate for both GANs under its stated threshold. The rate applies to the sample, distance and threshold used and provides no formal privacy guarantee.

**Bias.** MIT-BIH comes from 47 patients (25 men aged 32–89 and 22 women aged 23–89) recorded at a single US laboratory between 1975 and 1979. Synthetic beats inherit this narrow base and may not represent other populations, devices or modern recording conditions. Rare beats are concentrated in a few patients: record 208 holds 90% of the training F beats, so the F generators mostly learned one patient's fusion beats.

**Clinical validity.** Synthetic beats are research artefacts. They are not clinically validated and must not be used for diagnosis or presented as real patient data. The single-lead windows, the historical cohort and the beat-level evaluation restrict generalizability. The verification establishes waveform fitting, simulation and generation in the tested workflows. It provides no clinical validation.

**Misuse and labelling.** Realistic synthetic ECGs could be passed off as genuine records. Every saved synthetic set is marked as synthetic with its source. The console labels GAN outputs and simulator what-ifs as synthetic and credits PhysioNet for bundled real examples. The repository releases the code and small labelled example sets, not large synthetic datasets. [PhysioNet MIT-BIH data and license](https://physionet.org/content/mitdb/1.0.0/).

**Limitations of the study.** Three seeds per setup give spreads, not significance tests. The validation set has three patients, and one (record 118) dominates pooled validation AP. SimDCGAN training without a warm-up is unreliable on V. The S and F classifiers are at chance on unseen patients, so the augmentation question is answered for V only.

## 6. Conclusion

1. **Implementation.** SimHeart implements the SimGANs pipeline in PyTorch: the ECGSYN simulator validated against NeuroKit2, per-beat parameter fitting, DCGAN and SimDCGAN for S, V and F, and the Kachuee classifier on the patient-level split.
2. **Realism.** The Euler loss made generated beats smoother and closer to the heart model on S and F in every comparison, at a small cost in MMD. On F, SimDCGAN was also closer to real beats in wave timing and in the t-SNE map. No source, simulator included, was indistinguishable from real beats to a trained classifier.
3. **Detection on unseen patients.** For V, SimDCGAN augmentation consistently beat DCGAN augmentation, and the paper's V ordering reproduced, with a smaller margin. The gain over real-only training was small and uncertain. S and F stayed at chance in every setup, so the paper's S and F results did not reproduce under a patient-level split. Giving the classifier beat timing raised S detection more than any synthetic beats did, though with an uncertain margin.
4. **Responsible use.** No near-copies of training beats were found. The data's narrow patient base and the absence of clinical validation limit any use beyond research and teaching.

The SimHeart console makes the method inspectable: it fits the simulator to a beat, shows a what-if change, and compares generated beats with real ones. Clinical interpretation and patient-level screening performance require separate evaluation.

## 7. Contributions

The roles changed from the proposal during the project. Ahsan moved from data and evaluation to the user interface, and the data pipeline, classifier and experiments moved to Talha.

| Member | Contributions |
|---|---|
| Muhammad Talha Saquib | Data pipeline and patient-level split; ECGSYN simulator and parameter fitting; DCGAN, Euler loss and SimDCGAN; classifier, augmentation, train-on-synthetic and paper-protocol experiments; supplementary studies; results package; Python API and model bundle; console fixes after review |
| Ahsan Faizan | SimHeart console: the browser simulator and fitting, the Monitor, Morphology, Calibrate and Generate modules, and the FastAPI server |
| Moazzam Junaid | CSV import workflow in the console; medical review; technical report and presentation |

## References

1. T. Golany, D. Freedman and K. Radinsky, "SimGANs: Simulator-Based Generative Adversarial Networks for ECG Synthesis to Improve Deep ECG Classification," ICML, PMLR 119, pp. 3597–3606, 2020.
2. P. E. McSharry, G. D. Clifford, L. Tarassenko and L. A. Smith, "A dynamical model for generating synthetic electrocardiogram signals," IEEE Transactions on Biomedical Engineering, 50(3), pp. 289–294, 2003.
3. G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Engineering in Medicine and Biology Magazine, 20(3), pp. 45–50, 2001.
4. A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals," Circulation, 101(23), pp. e215–e220, 2000.
5. P. de Chazal, M. O'Dwyer and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Transactions on Biomedical Engineering, 51(7), pp. 1196–1206, 2004.
6. M. Kachuee, S. Fazeli and M. Sarrafzadeh, "ECG Heartbeat Classification: A Deep Transferable Representation," IEEE ICHI, pp. 443–444, 2018.
7. A. Radford, L. Metz and S. Chintala, "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks," arXiv:1511.06434, 2015.
8. D. Makowski et al., "NeuroKit2: A Python toolbox for neurophysiological signal processing," Behavior Research Methods, 53, pp. 1689–1696, 2021.
9. I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin and A. Courville, "Improved Training of Wasserstein GANs," NeurIPS, 2017.
10. AHA/ACCF/HRS, "Recommendations for the Standardization and Interpretation of the Electrocardiogram," Parts III and IV, Circulation and JACC, 2009.
