# SimHeart: Physics-Informed GAN for Synthetic Arrhythmia ECG Generation

**Technical report**

AI4009 Generative AI (Fall 2026), Section BCS-7A<br>
Instructor: Dr. Usman Ali<br>
FAST NUCES, Karachi Campus

| Team member | Student ID | Role |
|---|---|---|
| Muhammad Talha Saquib | 23K-0639 | Modelling, data pipeline and experiments |
| Ahsan Faizan | 23K-0615 | SimHeart console (user interface) |
| Moazzam Junaid | 23K-0630 | Medical review, report and presentation |

**GitHub repository:** <https://github.com/Muhammad-Talha-Saquib001/simheart>

**Date:** 29 November 2026

**Contents:** Summary, 1. Introduction, 2. Methods, 3. Results and interpretation, 4. Medical review, 5. Responsible AI and limitations, 6. Conclusion, 7. Contributions, References

## Summary

Computer programs that classify heartbeats often miss rare types of heartbeat, because there are few examples to learn from. SimHeart tests one way to fix this. It creates extra, synthetic heartbeats with a generative model (a GAN) that is guided by a mathematical model of the heart. The idea comes from the SimGANs paper (Golany et al., 2020). We built it in PyTorch, trained it on the MIT-BIH Arrhythmia Database and tested it on patients that the classifier had never seen.

What we found:

- The heart model made the generated beats smoother and closer to real heart physics for the two rarest beat types (S and F).
- For ventricular (V) beats, extra beats from the guided GAN worked better than extra beats from a plain GAN in all nine paired tests. They did not clearly beat training on real beats alone: the gain was 0.009 in average precision, which is within the margin of error.
- For S and F beats, the classifier stayed close to guessing on new patients, whatever extra beats we gave it. Giving it the timing of each beat helped S beats more than any synthetic beats did.
- No generated beat was a copy of a real training beat.

We also built a web application, the SimHeart console. It fits the heart model to a real beat, shows "what if" changes and compares generated beats with real ones. The synthetic beats are for research and teaching only, not for medical use.

## 1. Introduction

Deep learning classifiers recognise normal heartbeats well but often miss rare heartbeat types (arrhythmias), because there are few examples to learn from. In the MIT-BIH Arrhythmia Database, supraventricular ectopic (S) beats make up about 3% of all beats and fusion (F) beats about 2%. A generative model can create extra training examples. However, a plain GAN (generative adversarial network) learns only from data and knows nothing about how a heart works.

SimHeart is a PyTorch version of SimGANs. SimGANs adds an extra term, the Euler loss, to the training of a DCGAN (a common type of GAN). This term compares each generated beat with ECGSYN, a heart model made of ordinary differential equations (ODEs) that describe the P, QRS and T waves. The project asks one main question: **do synthetic beats from this simulator-guided GAN (SimDCGAN) help a classifier find rare beats in patients it has never seen, compared with no extra beats, beats from the heart model alone and beats from a plain DCGAN?** [Golany et al., SimGANs](https://proceedings.mlr.press/v119/golany20a.html).

The proposal set four objectives:

1. Build SimDCGAN in PyTorch and use it to generate synthetic S, ventricular ectopic (V) and F beats from MIT-BIH.
2. Measure whether the heart model makes generated beats more realistic than the same GAN without it, using similarity measures and the timing of the heart's waves.
3. Measure whether adding synthetic beats improves the detection of rare beats (precision, recall and F1) in new patients.
4. Look at the risks of using synthetic data: copying real patients' beats, bias in the data and the limits of synthetic data in medicine.

The proposal also listed three optional extras: fitting the model to a patient's beat, "what if" changes and an interactive demo. We built all three as the SimHeart console. Section 3 reports the main experiments first and the console afterwards.

## 2. Methods

**Data.** We use lead MLII of MIT-BIH, recorded 360 times per second (360 Hz). Each beat is cut into a window of 216 samples that starts 200 ms before the R peak, the tallest point of the beat. Patients are kept apart, following de Chazal et al. The DS1 records are split into 19 training records and three validation records (118, 205 and 223), and DS2 gives 22 test records. This means the test patients are never used for training. Records 201 and 202 come from the same person, one in training and one in test, so the results package also reports the results without record 202. We drop the Q group (paced and unclassifiable beats) and leave the paced records out of the split. [PhysioNet MIT-BIH database](https://physionet.org/content/mitdb/1.0.0/), [de Chazal et al., Table I and split description](https://citeseerx.ist.psu.edu/document?doi=1b6daa11728616118be91a3369c1c6ca3147115b&repid=rep1&type=pdf).

**Heart model and fitting.** ECGSYN describes each of the P, Q, R, S and T waves with three numbers: a height, a width and a position in the heart cycle. That makes 15 parameters in all. We solve the model step by step with the Euler method, so the computer can also work out how a change in each parameter changes the beat (the gradients). A test checks our PyTorch version against the ECGSYN version in NeuroKit2. The two agree with a correlation above 0.98 for the standard parameters. For every training beat, we search for the 15 parameters that best reproduce it, starting from five different points. Fit quality is measured by R², the share of the beat's shape that the model explains (1 is a perfect fit). The median R² was 0.982 for S, 0.986 for V and 0.983 for F. We rejected 30 of 4,389 beats whose fit had R² below 0.8. [McSharry et al.](https://doi.org/10.1109/TBME.2003.808805), [Makowski et al., NeuroKit2](https://doi.org/10.3758/s13428-020-01516-y).

**Generators.** We train one GAN per beat type. The generator turns 100 random numbers into a 216-sample beat, using transposed convolution layers with batch normalisation and ReLU. The discriminator learns to tell real beats from generated ones, using convolution layers with batch normalisation and LeakyReLU 0.2. Training uses the Adam optimiser at a learning rate of 0.0002, two generator updates for each discriminator update and 5,000 iterations. We keep the checkpoint whose beats are closest to the validation beats, measured by MMD (maximum mean discrepancy, a measure of how different two sets of beats are; lower is closer). SimDCGAN adds the Euler loss to the generator. For each generated beat, the Euler loss measures how far the change from one sample to the next is from the change that the ECGSYN equation predicts. The equation uses heart model parameters taken from real fitted beats of the same type. DCGAN and SimDCGAN are the same in every other way, so comparing them shows the effect of the heart model alone. [Radford et al., DCGAN](https://arxiv.org/abs/1511.06434).

**Classifier and testing.** The classifier is the residual network of Kachuee et al. (2018). For each rare beat type, it learns to separate that type from all other beats. We add extra training examples equal to 0.5×, 1× or 2× the number of real examples of that type. They come from four sources: the heart model, DCGAN, SimDCGAN and, as a control, repeated copies of real beats. The learning rate and the number of training rounds were chosen by a rule fixed before testing, using validation records only. Every setup was run with three seeds. The main measure is average precision (AP) on DS2. AP shows how well the classifier ranks the rare beats above the other beats: 1 is perfect, and a classifier that guesses scores about the share of rare beats in the data. Each difference comes with a paired 95% interval from 2,000 bootstrap resamples of DS2 patients. This means we redraw the test patients at random 2,000 times to see how much the result depends on which patients are tested. [Kachuee et al.](https://doi.org/10.1109/ICHI.2018.00092)

**Measures.** The table links each measure in the proposal to the section with its results.

| Category | Measure | Section |
|---|---|---|
| Usefulness | AP for each type, precision at the paper's recall, F1 and precision-recall curves on DS2 | 3.3 |
| Usefulness | Train on synthetic, test on real (TSTR) | 3.4 |
| Similarity | MMD, diversity, discriminative score, PCA and t-SNE | 3.1, 3.2 |
| Physiology | Euler residual, power above 40 Hz, NeuroKit2 wave intervals (close to QRS width and QT) | 3.1, 3.2 |
| Privacy | Distance from each synthetic beat to its nearest training beat, near-copy rate | 3.1 |

What the less common measures mean:

- **Precision and recall.** Precision is the share of flagged beats that really are the rare type. Recall is the share of rare beats that the classifier finds. **F1** combines the two into one score.
- **Diversity.** How different the beats in a set are from each other. A value of 1 means as varied as real beats.
- **Euler residual.** How far a beat is from the heart model's equation. Lower means it follows the model more closely.
- **Power above 40 Hz.** The share of a beat's energy in fast wiggles. Real heartbeats have little of it, so lower means smoother.
- **Near-copy rate.** The share of generated beats that are almost identical to a training beat.

### 2.1 Application workflows

| Workflow | Input | Output |
|---|---|---|
| Calibrate and simulate | A bundled MIT-BIH validation beat, or a CSV file from one lead with 216 samples at 360 Hz and the R peak at sample index 72 | The heart model's beat fitted to the input, and a synthetic beat after changing one fitted parameter |
| GAN generation | A beat type (S, V or F), a trained checkpoint and a random seed | New beats of that type from DCGAN and SimDCGAN, shown next to real validation beats |

### 2.2 Deviations from SimGANs and the proposal, and reproducibility

| Area | What SimHeart does |
|---|---|
| ECG scaling and integration | Beats are scaled to the range the authors intended for the heart model, −0.01563 to 0.042557. Each Euler step is 1/216 of a heart cycle. Wave positions wrap around at ±180°, and the slow baseline drift has a size of 0.005 in model units. |
| Parameter fitting and sampling | The fitting keeps widths positive and keeps the waves in order. It uses five starting points and ignores the last 50 ms of S beats. To draw new parameters, we take real fitted parameter sets and change them at random by 2%, instead of using the paper's Gaussian distribution for each type. In the hand-off checks, 89 to 91% of these draws gave a plausible beat, against 6 to 17% for independent Gaussian draws. These numbers come from the project's own checks. |
| GAN architecture and loss | The generator has seven transposed convolution layers, as in the authors' code. The paper's text says six. The Euler loss weight is 0.0047. In our V test of different weights, a weight of 1.0 made the generator fail (collapse). |
| WGAN-GP fallback | The proposal planned to switch to WGAN-GP, a more stable kind of GAN training, if the standard GAN did not converge. We did not use it for the main study. V trained well. On S and F, the best checkpoint matched the real-data MMD reference, although the discriminator overpowered the generator late in training. Both models had this problem, so the comparison stays fair. A separate WGAN-GP study is in Section 3.6. |
| Classifier and evaluation | The classifier uses 216 samples at 360 Hz (Kachuee et al. use 187 samples at 125 Hz). The main experiment tests three amounts of extra beats on DS2 (the paper tests seven). The paper's whole-database method is used only to compare with the paper. |
| Tools | Python 3.14 instead of 3.11. The interactive demo is a React web app with a FastAPI server instead of Streamlit or Gradio, because the heart model and the fitting run in the browser. Experiments run as scripts, and a walkthrough notebook shows the main steps. |

The main training runs used Python 3.14. A second, separate installation used Python 3.12 and the saved models. It gave exactly the same DS2 AP for 114 of 126 classifier runs. All 12 differences were for S with 2× extra beats. A follow-up check found differences of up to about 0.016 AP.

The final console combines UI revision `4bfe050` with CSV import in the browser. The production build and the frontend tests passed, and so did all Python tests, including the data and API checks. With the FastAPI server and the six trained models running, we checked all four modules in a browser: calibration with bundled and imported beats, and resampling for S, V and F. [SimHeart UI revision](https://github.com/Muhammad-Talha-Saquib001/simheart/commit/4bfe050ed72e24672f63bbe75b19f2b5675f7bf3).

SimHeart is our own implementation. We took some constants and layer settings from the authors' code, as cited. We also ran the near-copy check on beats from the heart model, because its parameters came from real beats. The raw MIT-BIH records are stored in the repository; the trained model weights are not. [Golany et al., SimGANs](https://proceedings.mlr.press/v119/golany20a.html).

## 3. Results and interpretation

All values in Sections 3.1 to 3.6 come from the SimHeart results package (`outputs/report/results.md`, made by `scripts/reproduce_results.py`). Values are the mean ± standard deviation over three generator seeds unless stated otherwise.

### 3.1 Fidelity, physiology and privacy

Each source made 2,000 beats per type. We compared them with real validation beats from other patients. The *real* row is a reference: real training beats compared in the same way. In the table, ↓ means lower is better.

| Class | Source | MMD ↓ | Diversity (1 = real) | Euler residual ↓ | Power above 40 Hz ↓ | Near-copy rate |
|---|---|---|---|---|---|---|
| S | real | 0.117 | 1.52 | 7.56 | 0.0087 | 0 |
| S | heart model | 0.115 ± 0.003 | 1.57 ± 0.04 | 0.94 ± 0.01 | 0.0028 | 0.004 |
| S | DCGAN | 0.109 ± 0.006 | 1.51 ± 0.07 | 15.73 ± 3.12 | 0.0149 ± 0.0018 | 0 |
| S | SimDCGAN | 0.115 ± 0.009 | 1.44 ± 0.06 | 14.60 ± 3.00 | 0.0133 ± 0.0020 | 0 |
| V | real | 0.129 | 1.07 | 5.57 | 0.0011 | 0 |
| V | heart model | 0.132 ± 0.005 | 1.11 ± 0.00 | 2.46 ± 0.06 | 0.0006 | 0 |
| V | DCGAN | 0.124 ± 0.009 | 1.06 ± 0.02 | 7.42 ± 0.44 | 0.0019 ± 0.0003 | 0 |
| V | SimDCGAN | 0.311 ± 0.277 | 0.72 ± 0.51 | 347.88 ± 480.85 | 0.3014 ± 0.4246 | 0 |
| F | real | 0.087 | 0.88 | 3.26 | 0.0021 | 0 |
| F | heart model | 0.103 ± 0.002 | 0.87 ± 0.02 | 1.08 ± 0.01 | 0.0020 | 0.001 |
| F | DCGAN | 0.105 ± 0.015 | 0.97 ± 0.13 | 18.05 ± 6.94 | 0.0099 ± 0.0034 | 0 |
| F | SimDCGAN | 0.131 ± 0.066 | 0.77 ± 0.04 | 7.37 ± 2.99 | 0.0041 ± 0.0021 | 0 |

![Real validation V beats next to heart model, DCGAN and SimDCGAN beats](figures/generators-ventricular.png)

*Figure 1. Real validation V beats next to synthetic V beats from the heart model, DCGAN and SimDCGAN (seed 0). The shaded band shows where real beats lie, from the 10th to the 90th percentile. Amplitude is in model units. The figure labels the heart model "simulator".*

**Interpretation.** All generators are close to the real-data reference on MMD and diversity. The differences between them are small compared with the gap between training and validation patients. On the two small classes, the Euler loss does its job. SimDCGAN beats are smoother than DCGAN beats in every seed (power above 40 Hz: S 0.013 against 0.015, F 0.004 against 0.010). They also follow the heart model more closely (Euler residual for F 7.4 against 18.0 in 3 of 3 seeds, and for S 14.6 against 15.7 in 2 of 3). The cost is a slightly higher MMD on S and F. The V averages are pulled up by one failed run (SimDCGAN seed 2, Section 3.6). The other two V SimDCGAN seeds have the lowest MMD of any V generator. **Privacy:** neither GAN made near-copies of training beats (near-copy rate 0%, and at most 0.4% for the heart model). Generated beats are closer to the training beats (median distance 1.0 to 1.2) than other patients' real beats are (1.6 to 2.7). This is expected from a model of those patients and does not mean the model memorised them.

### 3.2 Measures from the proposal: discriminative score, wave intervals and embeddings

We ran three more measures from the proposal on the saved synthetic sets. Each compares a source with the real training beats of the same type, over three generator seeds.

- **Discriminative score.** We trained a ResNet to tell real beats from synthetic ones. It separated every source almost perfectly: AUC 0.97 to 1.00 for the heart model, DCGAN and SimDCGAN alike (an AUC of 1 means perfect separation). Two separate halves of real beats stayed at chance (AUC 0.47 to 0.58). So no generator was indistinguishable from real data, and this measure did not rank the generators.
- **Wave intervals.** We measured wave timings with NeuroKit2's wave detection. These are times between wave peaks, so they are shorter than clinical QRS and QT values. On F, SimDCGAN was close to real (Q to S 219 to 236 ms against 233 ms; Q to the end of T 378 to 411 ms against 408 ms). DCGAN varied widely between seeds (Q to S 83 to 225 ms). On S, the heart model was closest to real, and both GANs gave a shorter Q to S time. On V, the detector found the waves in only 71% of real beats, so the V timings are not reliable.
- **PCA and t-SNE.** These methods draw the beats as points on a 2D map. For F, SimDCGAN beats lay along the real ones, while DCGAN beats formed separate clusters. On S and V, both GANs formed clusters that no real beat reached.

### 3.3 Detection on unseen patients (DS2)

These are the four setups from the proposal, each with 1× extra beats. AP is the main measure. Precision is read at the recall that the paper reports for each type (S 0.41, V 0.91, F 0.60).

| Class | Setup | Test AP | Precision at paper recall | F1 |
|---|---|---|---|---|
| S | real only | 0.067 ± 0.029 | 0.082 ± 0.039 | 0.093 ± 0.031 |
| S | + heart model | 0.053 ± 0.032 | 0.073 ± 0.044 | 0.079 ± 0.036 |
| S | + DCGAN | 0.078 ± 0.045 | 0.075 ± 0.031 | 0.073 ± 0.030 |
| S | + SimDCGAN | 0.050 ± 0.025 | 0.057 ± 0.020 | 0.077 ± 0.041 |
| V | real only | 0.899 ± 0.006 | 0.503 ± 0.148 | 0.713 ± 0.092 |
| V | + heart model | 0.896 ± 0.016 | 0.548 ± 0.220 | 0.762 ± 0.094 |
| V | + DCGAN | 0.872 ± 0.038 | 0.410 ± 0.112 | 0.686 ± 0.069 |
| V | + SimDCGAN | 0.908 ± 0.027 | 0.610 ± 0.147 | 0.745 ± 0.082 |
| F | real only | 0.007 ± 0.001 | 0.009 ± 0.001 | 0.001 ± 0.001 |
| F | + heart model | 0.007 ± 0.001 | 0.009 ± 0.001 | 0.003 ± 0.002 |
| F | + DCGAN | 0.007 ± 0.000 | 0.009 ± 0.001 | 0.000 ± 0.000 |
| F | + SimDCGAN | 0.006 ± 0.001 | 0.008 ± 0.001 | 0.000 ± 0.000 |

![Precision-recall curves for V on DS2](figures/ventricular-precision-recall.png)

*Figure 2. Precision-recall curves for V on DS2 for each setup at 1×, averaged over seeds. In the legend, "simulator" is the heart model and "oversample" is repeated real beats.*

The intervals for differences below are paired 95% intervals from 2,000 resamples of DS2 patients. When an interval includes zero, the difference could be due to chance.

| Comparison | Estimate | Meaning |
|---|---:|---|
| V real-only test AP | 0.899 [0.714, 0.973] | Which patients are tested changes the result far more than the seed does (±0.006 AP). |
| V at 1×, SimDCGAN minus DCGAN | +0.036 [−0.001, +0.090] | The estimate favours SimDCGAN, but the interval includes zero. |
| V at 1×, SimDCGAN minus real-only | +0.009 [−0.007, +0.055] | The gain over training on real beats alone is uncertain. |
| V at 1×, extra study with 10 generators per model, SimDCGAN minus DCGAN | +0.029 [+0.004, +0.079] | The advantage held in this extra study. A follow-up analysis showed that it depended on which generators were included. |
| V at 1×, warm-up SimDCGAN minus real-only | −0.038 [−0.093, −0.011] | More reliable GAN training did not lead to a higher test AP here. |

![V test AP differences with patient-bootstrap intervals](figures/ventricular-bootstrap.png)

*Figure 3. Paired differences in V average precision on DS2. The red intervals mark the two main comparisons. In the labels, "control" is training on real beats only.*

**Interpretation.** *V* is the only type that the classifier detects in new patients. SimDCGAN was the only setup whose mean AP was above real-only training at every amount (0.5×, 1× and 2×). It beat DCGAN at the same amount in all nine paired comparisons. Its gain over real-only training was small (+0.005 to +0.013 AP), and its interval includes zero. The clearer effect is that DCGAN beats (−0.02 to −0.03 AP) and repeated real beats lowered AP, while SimDCGAN beats did not. At the paper's recall, precision rose from 0.50 to 0.61 with SimDCGAN, against 0.41 with DCGAN, with a large spread. *S and F* stayed at or near chance in every setup (S is 3.7% of DS2 beats and F is 0.8%), so extra beats could not help. Doctors recognise S beats by their early timing, which a classifier that sees one beat at a time cannot see (Section 4.2). For F, 90% of the training beats come from one patient (record 208) and 93% of the test beats come from another (record 213). Beat shapes learned from one patient did not carry over to the other.

### 3.4 Train on synthetic, test on real

We trained the classifier with synthetic rare beats only (plus real beats of the other types), then tested it on real DS2 beats.

| Class | Synthetic beats from | Test AP | F1 |
|---|---|---|---|
| S | heart model / DCGAN / SimDCGAN | 0.057 / 0.078 / 0.067 | 0.082 / 0.131 / 0.078 |
| V | heart model / DCGAN / SimDCGAN | 0.753 ± 0.166 / 0.833 ± 0.077 / 0.640 ± 0.395 | 0.653 / 0.761 / 0.606 |
| F | heart model / DCGAN / SimDCGAN | 0.012 / 0.010 / 0.012 | 0.016 / 0.016 / 0.017 |

**Interpretation.** Trained on synthetic V beats alone, the classifier still found real V beats in new patients. The two working SimDCGAN seeds gave the best results (AP 0.91 and 0.93, close to the 0.90 from training on real beats). DCGAN gave 0.73 to 0.90 and the heart model 0.52 to 0.88. The failed SimDCGAN seed gave AP 0.08, which explains the large spread. When its training succeeds, SimDCGAN gives the most useful synthetic V beats. S and F were at chance, as in Section 3.3.

### 3.5 Comparison with the SimGANs paper

The paper's Table 1 trains on DS1 and tests on the whole MIT-BIH database, including the training patients. When we repeated that method, the V order matched the paper at recall 0.91: precision was 0.63 for SimDCGAN and 0.59 for DCGAN, against 0.84 and 0.72 in the paper. The S and F values did not reproduce.

| Class | Recall | Paper: DCGAN / SimDCGAN precision | Ours, whole database (1×) | Ours, DS2 only (1×) |
|---|---|---|---|---|
| S | 0.41 | 0.58 / 0.80 | 0.09 / 0.06 | 0.07 / 0.06 |
| V | 0.91 | 0.72 / 0.84 | 0.59 / 0.63 | 0.41 / 0.61 |
| F | 0.60 | 0.20 / 0.40 | 0.02 / 0.02 | 0.01 / 0.01 |

On the training patients, precision was 0.97 to 0.98 for V and F and 0.82 to 0.94 for S. This is above the paper's values, and every setup looked alike. On new patients, it fell to near chance for S and F. So a whole-database number depends mostly on the mix of seen and unseen patients. The paper's S and F values lie between our seen and unseen results. This would fit a test in which most beats come from patients seen in training. The paper does not give enough detail to check this, so it remains a guess. [Golany et al., SimGANs Table 1](https://proceedings.mlr.press/v119/golany20a.html).

### 3.6 Supplementary studies

We added these studies after the main results. Each design was written down before it was run.

- **Training reliability (V, 10 seeds per model).** Without a warm-up, SimDCGAN failed in 6 of 10 runs, against 0 of 10 for DCGAN. A warm-up, which raises the Euler weight step by step over the first 1,000 iterations, removed the failures (0 of 10) with no measurable cost in MMD.
- **Warm-up generators as extra training data.** The more reliable SimDCGAN lowered V AP compared with real-only training (−0.038 [−0.093, −0.011]).
- **Ten generators per model (V).** SimDCGAN stayed above DCGAN (+0.029 [+0.004, +0.079]). However, most of its advantage came from failed generators, whose noise-like beats did no harm. Realistic synthetic beats tended to lower AP slightly.
- **Euler loss variations (V).** We tried weights of ¼× and 4×, picking the best of 16 parameter pairings, and the paper's Gaussian sampler. Each moved the Euler residual in the expected direction, but every version stayed within 0.01 AP of the standard setup.
- **Stabilising S and F.** Spectral normalisation with label smoothing in the discriminator removed its advantage over the generator, but all 12 generators collapsed.
- **WGAN-GP for S and F.** This is the proposal's backup plan for unstable training (a Wasserstein loss with a gradient penalty; 12 runs, 3 seeds). It removed the collapse seen above: no run failed. Only SimDCGAN on F met the success rule we set before the runs. Its MMD fell from 0.131 to 0.089 and its Euler residual from 7.4 to 3.7, although MMD was lower in only one of three paired seeds. DCGAN got worse on both types. On F, its beats ended in a sudden jagged segment that the SimDCGAN runs avoided, most likely because the Euler loss penalises such jumps. We did not test these generators as extra training data, because S and F detection is at chance. [Gulrajani et al., WGAN-GP](https://arxiv.org/abs/1704.00028).
- **Beat timing as classifier input.** Following the rhythm finding in Section 4.2, we retrained the real-only classifier with two timing values per beat: the time since the previous beat, and that time compared with the recent rhythm. S AP rose from 0.067 to 0.110 (+0.043 [−0.005, +0.140], higher in 2 of 3 seeds), and S F1 from 0.093 to 0.184. The interval includes zero, but the gain is larger than any synthetic-beat setup gave S. V AP barely changed (−0.012 [−0.049, +0.010]), and F did not change.

### 3.7 The SimHeart console: calibration and simulation

For the calibration test in the console, we used the first V beat in the default batch, from MIT-BIH record **223**. After 300 fitting steps, the browser and a separate Python check both reported **R² = 0.9254** to four decimal places. **Wide QRS** multiplied the fitted Q, R and S widths by 1.6. The model's QRS estimate rose from **128 ms to 154 ms**. **Clear** brought back the original fitted beat and the 128 ms estimate.

![SimHeart comparing a MIT-BIH beat, the fitted beat and the Wide QRS simulation](figures/wide-qrs-what-if.png)

*Figure 4. The console shows the record 223 beat, the fitted beat and the Wide QRS version on one plot. Amplitude is in model units.*

In the final console, the browser fit for `synthetic-test-beat.csv` gave **R² = 0.9878**. **T wave ×2** changed the simulated beat, while the PR, QRS and QT estimates stayed at 76, 93 and 326 ms. **Clear** brought back the fitted beat. The test file held 216 aligned synthetic samples. The browser scales and fits imported beats on the user's own computer. It warns when a beat may be misaligned but still allows fitting.

### 3.8 The SimHeart console: live generation

For each type, **Generate** used the default checkpoint and a batch of 32 beats. The first view used random state 0, and one **Resample** used random state 1. Both GANs returned 32 valid 216-sample beats on each draw, and the generated beats changed between draws. The real comparison set had 32 different beats for S and V and all 25 available beats for F. Resampling changed the real sets for S and V. For F, the same 25 real beats were used both times.

| Class and draw | MMD² vs real | Diversity (10⁻³) | Power above 40 Hz |
|---|---|---|---|
| S, initial | 0.1516 / 0.1269 | 193.27 / 250.89 | 1.62% / 0.86% |
| S, resample | 0.0920 / 0.1298 | 200.87 / 174.70 | 1.50% / 1.06% |
| V, initial | 0.1790 / 0.1766 | 229.18 / 233.46 | 0.16% / 0.09% |
| V, resample | 0.0441 / 0.0172 | 286.09 / 295.02 | 0.13% / 0.12% |
| F, initial | 0.0855 / 0.0509 | 122.38 / 119.93 | 0.48% / 0.21% |
| F, resample | 0.0882 / 0.0636 | 118.80 / 119.27 | 0.51% / 0.19% |

Each pair is **DCGAN / SimDCGAN**. The checkpoint seeds were 2 / 1 for S, 1 / 1 for V and 2 / 0 for F. UI revision `4bfe050` gave the same six rows at the shown precision. MMD² is the console's estimate of how different the batch is from the real batch. Diversity is the average distance between beats in a batch, in thousandths. Power above 40 Hz is the median share of each beat's energy above that frequency.

**Interpretation.** SimDCGAN had less high-frequency power in all six paired batches. Its MMD² was lower in both V draws, both F draws and the first S draw. In the second S draw, DCGAN had the lower MMD². Diversity was higher for SimDCGAN in four of the six comparisons. These results describe these particular batches and default checkpoints, and they agree with the offline measures in Section 3.1.

The prepared dataset has **389 training, 25 validation and 388 test F beats**. Record 208 gives 372 of the training F beats, and record 213 gives 362 of the test F beats. PhysioNet lists 373 fusion annotations for record 208 and 362 for record 213. Our counts are the beat windows we kept for modelling. [PhysioNet records directory](https://physionet.org/files/mitdb/1.0.0/mitdbdir/records.htm).

## 4. Medical review

The project uses the standard AAMI groups: N = N/L/R/e/j, S = A/a/J/S, V = V/E and F = F. The excluded Q group contains /, f and Q. The AAMI N group includes bundle branch block beats. [de Chazal et al., Table I](https://citeseerx.ist.psu.edu/document?doi=1b6daa11728616118be91a3369c1c6ca3147115b&repid=rep1&type=pdf), [PhysioNet annotation reference](https://physionet.org/static/lightwave/doc/annotations.html).

For adults, complete right bundle branch block (RBBB) needs a QRS of at least 120 ms together with typical shapes in the ECG leads. The AHA/ACCF/HRS guidance gives practical limits for a long rate-corrected QT of 450 ms in adult men and 460 ms in adult women. These are general reference points. In this dataset, a beat's class is set by its type, not by a QRS or QT limit, and the console's model-based intervals are only illustrations. Measuring QT needs the end of the T wave and the heart rate. A 0.6 s window from one lead can cut off the end of the beat and does not reliably show the interval before it. Amplitudes are shown in model units. [AHA/ACCF/HRS ECG interpretation Part III](https://www.ahajournals.org/doi/10.1161/CIRCULATIONAHA.108.191095), [Part IV](https://www.jacc.org/doi/10.1016/j.jacc.2008.12.014).

PhysioNet lists 2,166 RBBB annotations and 16 PVCs (premature ventricular contractions) in record 118. Our extraction kept 2,165 beats in group N and 16 in group V for that record. The results package reports that this record dominated the pooled validation AP while the classifier was being tuned. The classifier sees one beat window at a time and has no separate input for the interval before the beat. The real-only DS2 AP was 0.067 for S and 0.007 for F. The study did not prove the causes of these low scores. [PhysioNet record 118](https://physionet.org/files/mitdb/1.0.0/mitdbdir/records.htm), [de Chazal et al., morphology and interval features](https://pubmed.ncbi.nlm.nih.gov/15248536/).

At a fixed recall, higher precision means that more of the flagged beats really are the rare type. The study measured performance per beat on MIT-BIH. It did not measure screening performance per patient or the review workload for doctors.

### 4.1 Waveform observations

The review covered the S, V and F generator comparisons and fit panels, the V development checkpoints for both GANs, the S SimDCGAN development checkpoint and the failed V SimDCGAN checkpoint. The comparisons use the original hand-off figures and their real validation bands.

| Class | What the examples show |
|---|---|
| S, supraventricular ectopic | Many GAN examples keep the sharp central complex. Some have large or jagged swings late in the beat, outside the real validation band. A few development examples show a second sharp spike near 400 ms. From a single window, we cannot tell where that spike came from. |
| V, ventricular ectopic | The working checkpoints show a clear central complex in a range of shapes. In both GAN development plots, the median after the main complex differs from the real median. The failed SimDCGAN seed 2 shows repeated small oscillations and lacks the clear complex near 0 ms that the real beats have. |
| F, fusion | The generated sets show sharp peaks grouped closely together. Some DCGAN examples have clearly jagged segments or large late swings. The examples vary little in shape, and a single scaled beat cannot show whether a complex really came from fusion. |

### 4.2 Rhythm context and clinical interpretation

We looked at the 16 DS2 records that have both S and N beats with a known previous interval. There, the median time since the previous beat was **722.2 ms for S** (1,837 beats) and **802.8 ms for N** (31,287 beats). The median for S was shorter in **15 of 16** records. This simple check used the beat windows we kept and the previous beat label in the same record. The classifier sees a single window without that interval, so this timing information was not available to it. A follow-up that gave the classifier this timing is in Section 3.6. [de Chazal et al., morphology and interval features](https://pubmed.ncbi.nlm.nih.gov/15248536/).

For record 118, the results package shows RBBB as the main beat type. It also reports lower pooled V precision in validation than on DS2 under the paper's fixed-recall method. Wide complexes can come from the ventricles, or from a normal impulse that is conducted abnormally. This overlap gives a clinical reason for the confusion. The analysis does not prove that width caused any particular prediction. [PhysioNet record 118](https://physionet.org/files/mitdb/1.0.0/mitdbdir/records.htm), [ACC/AHA/HRS guidance on wide-complex rhythms](https://www.hrsonline.org/wp-content/uploads/2025/02/2015-Guideline-for-the-Management-of-Patients-With-SVT.pdf).

The adult QRS and QT values above are clinical reference points. This study's short single-lead windows and labels cannot set separate QRS or QT ranges for S, V and F. The shape review points out beats worth a closer look, but it does not confirm the clinical class of any single beat.

## 5. Responsible AI and limitations

**Privacy and memorisation.** The nearest-neighbour check found no near-copies for either GAN at its stated threshold. This result applies to the sample, distance and threshold we used. It is not a formal privacy guarantee.

**Bias.** MIT-BIH comes from 47 patients (25 men aged 32 to 89 and 22 women aged 23 to 89), recorded at one US laboratory between 1975 and 1979. Synthetic beats inherit this narrow base and may not represent other populations, devices or modern recordings. Rare beats come from only a few patients: record 208 holds 90% of the training F beats, so the F generators mostly learned one patient's fusion beats.

**Clinical validity.** Synthetic beats are research material. They are not clinically validated. They must not be used for diagnosis or presented as real patient data. The single-lead windows, the old patient group and the per-beat testing limit how far the results apply. Our checks show that fitting, simulation and generation work in the tested workflows. They do not show clinical validity.

**Misuse and labelling.** Realistic synthetic ECGs could be passed off as real records. Every saved synthetic set is marked as synthetic, with its source. The console labels GAN beats and what-if beats as synthetic and credits PhysioNet for the real example beats. The repository shares the code and small labelled example sets, not large synthetic datasets. [PhysioNet MIT-BIH data and license](https://physionet.org/content/mitdb/1.0.0/).

**Limitations of the study.** Three seeds per setup show the spread, but they are not significance tests. The validation set has only three patients, and one of them (record 118) dominates the pooled validation AP. SimDCGAN training without a warm-up is unreliable on V. The S and F classifiers are at chance on new patients, so the question about extra beats is answered for V only.

## 6. Conclusion

1. **Implementation.** SimHeart builds the SimGANs pipeline in PyTorch: the ECGSYN heart model (checked against NeuroKit2), fitting the model to each beat, DCGAN and SimDCGAN for S, V and F, and the Kachuee classifier tested on separate patients.
2. **Realism.** The Euler loss made generated beats smoother and closer to the heart model on S and F in every comparison, at a small cost in MMD. On F, SimDCGAN beats were also closer to real beats in wave timing and on the t-SNE map. No source, including the heart model, was indistinguishable from real beats to a trained classifier.
3. **Detection in new patients.** For V, beats from SimDCGAN were consistently better extra training data than beats from DCGAN, and the paper's V order was reproduced with a smaller margin. The gain over training on real beats alone was small and uncertain. S and F stayed at chance in every setup, so the paper's S and F results did not reproduce when patients were kept separate. Giving the classifier the timing of each beat raised S detection more than any synthetic beats did, though the margin is uncertain.
4. **Responsible use.** We found no near-copies of training beats. The small patient base and the lack of clinical testing limit any use to research and teaching.

The SimHeart console makes the method easy to inspect. It fits the heart model to a beat, shows a what-if change and compares generated beats with real ones. Medical interpretation and screening performance for patients would need a separate evaluation.

## 7. Contributions

The roles changed from the proposal during the project. Ahsan moved from data and evaluation to the user interface, and the data pipeline, classifier and experiments moved to Talha.

| Member | Contributions |
|---|---|
| Muhammad Talha Saquib | Data pipeline and patient-level split; ECGSYN heart model and parameter fitting; DCGAN, Euler loss and SimDCGAN; classifier, extra-data, train-on-synthetic and paper-method experiments; supplementary studies; results package; Python API and model bundle; console fixes after review |
| Ahsan Faizan | SimHeart console: the heart model and fitting in the browser, the Monitor, Morphology, Calibrate and Generate modules, and the FastAPI server |
| Moazzam Junaid | CSV import in the console; medical review; technical report and presentation |

## References

1. T. Golany, D. Freedman and K. Radinsky, "SimGANs: Simulator-Based Generative Adversarial Networks for ECG Synthesis to Improve Deep ECG Classification," ICML, PMLR 119, pp. 3597-3606, 2020.
2. P. E. McSharry, G. D. Clifford, L. Tarassenko and L. A. Smith, "A dynamical model for generating synthetic electrocardiogram signals," IEEE Transactions on Biomedical Engineering, 50(3), pp. 289-294, 2003.
3. G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Engineering in Medicine and Biology Magazine, 20(3), pp. 45-50, 2001.
4. A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals," Circulation, 101(23), pp. e215-e220, 2000.
5. P. de Chazal, M. O'Dwyer and R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Transactions on Biomedical Engineering, 51(7), pp. 1196-1206, 2004.
6. M. Kachuee, S. Fazeli and M. Sarrafzadeh, "ECG Heartbeat Classification: A Deep Transferable Representation," IEEE ICHI, pp. 443-444, 2018.
7. A. Radford, L. Metz and S. Chintala, "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks," arXiv:1511.06434, 2015.
8. D. Makowski et al., "NeuroKit2: A Python toolbox for neurophysiological signal processing," Behavior Research Methods, 53, pp. 1689-1696, 2021.
9. I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin and A. Courville, "Improved Training of Wasserstein GANs," NeurIPS, 2017.
10. AHA/ACCF/HRS, "Recommendations for the Standardization and Interpretation of the Electrocardiogram," Parts III and IV, Circulation and JACC, 2009.
