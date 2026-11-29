# simheart
SimHeart creates synthetic heartbeats of rare types and tests whether they help a classifier find those rare beats in new patients. It is a PyTorch version of SimGANs (ICML 2020): a GAN whose training is guided by a mathematical model of the heart. It uses the MIT-BIH Arrhythmia Database.

Course project for AI4009 Generative AI (Fall 2026, FAST NUCES Karachi), by Muhammad Talha Saquib, Ahsan Faizan and Moazzam Junaid.

## Submission contents

Where to find each part of the submission:

| Item | Where |
|---|---|
| Technical report | [docs/simheart-technical-report.pdf](docs/simheart-technical-report.pdf) (made from [docs/simheart-technical-report.md](docs/simheart-technical-report.md) by `scripts/build_report_pdf.py`) |
| Project proposal | [docs/project-proposal.docx](docs/project-proposal.docx) |
| Presentation | [docs/simheart-presentation.pptx](docs/simheart-presentation.pptx) |
| Research paper followed | [papers/](papers/) (SimGANs, Golany et al., ICML 2020) |
| Dataset | [data/raw/mitdb/](data/raw/) (MIT-BIH Arrhythmia Database, the 44 records used) |
| Notebook | [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb) |
| Application | [frontend/](frontend/) (the SimHeart console) and [src/simheart/server.py](src/simheart/server.py) (its server); see [SimHeart console](#simheart-console-web-user-interface) |
| Code, scripts and tests | [src/simheart/](src/simheart/), [scripts/](scripts/), [configs/](configs/), [tests/](tests/) |
| Labelled synthetic examples | [examples/](examples/) |

The trained models (about 270 MB) are too large to store here. `scripts/reproduce_results.py` trains them, and `scripts/export_models.py` packs them into the model bundle that the notebook and the console use.

## Setup

Requires Python 3.11 or newer (developed on 3.14) and, for training, an NVIDIA GPU.
Everything installs into a `.venv` folder inside the repository.

```bash
python3 -m venv .venv
.venv/bin/pip install --no-cache-dir -r requirements.txt
.venv/bin/pip install --no-cache-dir --no-deps -e .
```

`requirements.txt` pins the exact versions used for the reported results.
`--no-cache-dir` stops pip from keeping a copy of the downloads (PyTorch is about 3 GB) in your home folder.
pip unpacks packages in the system's temporary folder; if it reports "No space left on device" (for example where `/tmp` is a small RAM disk), run the install with `TMPDIR` set to a folder on a larger disk, e.g. `mkdir -p .tmp && TMPDIR=.tmp .venv/bin/pip install ...`, then delete `.tmp`.

Check that PyTorch sees the GPU:

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

## Prepare the data

```bash
.venv/bin/python scripts/prepare_data.py
```

The 44 MIT-BIH records used (83 MB) are included in `data/raw/mitdb/`; see [data/raw/README.md](data/raw/README.md) for the source and licence. Any missing record is downloaded from PhysioNet. The script cuts every N, S, V and F beat into a 216-sample window (200 ms before to 400 ms after the R-peak, lead MLII), and writes:

- `data/processed/beats.npz`: beats in millivolts with their class, record, patient and R-peak position.
- `data/processed/splits.json`: the patient-level train / validation / test record lists.
- `outputs/tables/`: class counts per record and per split, and every annotation that was left out and why.
- `outputs/figures/examples_by_class.png`: example beats of each class.

Settings are in `configs/data.yaml`. Apart from the raw records, `data/` and `outputs/` are not tracked by Git.

## Reproduce the results

After [setup](#setup) and [data preparation](#prepare-the-data), three commands reproduce everything. All are resumable: rerunning skips finished work.

```bash
.venv/bin/python scripts/fit_params.py          # simulator parameters per beat (~4 min, GPU)
.venv/bin/python scripts/train_all.py           # DCGAN and SimDCGAN, S/V/F, 3 seeds (~2 h, GPU)
.venv/bin/python scripts/reproduce_results.py   # everything after training (GPU; steps 18-29 alone take about 6.3 h)
```

`reproduce_results.py` first checks that all 18 training runs finished (`--check` does only that). It then runs, in order:
1. the final generator evaluation and the synthetic beat sets (`data/synthetic/`);
2. the generator summaries;
3. the model bundle for applications;
4. the API demo;
5. a validation-only classifier pilot, whose settings are chosen by a fixed rule;
6. the augmentation experiments;
7. train-on-synthetic;
8. their summaries;
9. confidence intervals over test patients (a patient-level bootstrap of the saved test scores; no retraining);
10. the SimGANs paper's evaluation protocol (the same fine-tuning, scored on the whole database, split into training, validation and test patients);
11. its summary and a reproducibility check;
12. a training-reliability study: DCGAN, SimDCGAN and SimDCGAN with a warm-up of the Euler loss, V only, 10 seeds each;
13. its failure rates and the warm-up's effect;
14. to 17. a supplementary V augmentation with the warm-up generators (seeds 0 to 2): their evaluation and synthetic sets, augmentation, train-on-synthetic and a summary with confidence intervals on the same bootstrap replicates;
18. to 21. the main V comparison repeated over 10 generators per model (seeds 3 to 9 added): their evaluation, augmentation, train-on-synthetic and a summary;
22. to 26. an ablation of the Euler loss on V (weight ¼× and 4×, best-of-16 pairing, the paper's Gaussian sampler; 10 seeds each, all with the warm-up): training, evaluation, augmentation at 1×, train-on-synthetic and a summary;
27. to 29. a stabilisation attempt for the S and F GANs (spectral normalisation and label smoothing in the discriminator, 3 seeds): training, evaluation and a summary;
30. to 32. WGAN-GP for the S and F GANs (the proposal's fallback for unstable training, 3 seeds): training, evaluation and a summary;
33. and 34. beat timing as classifier input: the real-only classifier with two RR-interval features per beat, and a summary with patient-bootstrap intervals;
35. the proposal's remaining measures: discriminative score, NeuroKit2 wave intervals and PCA/t-SNE embeddings;
36. the report package.

Steps 18 to 36 can also run unattended with `scripts/run_queue.py`: one step at a time, with step markers so a rerun resumes where it stopped, a free-memory watchdog and a progress log (see its docstring for the launch command).

Decisions that could otherwise be tuned on test data follow pre-set rules that use validation data only (`simheart.reporting`):
- **Classifier settings:** the learning rate with the best validation AP, then the best epoch count at that rate.
- **Default UI generator:** the seed with the lowest validation MMD.

Settings live in `configs/` (`data`, `fitting`, `dcgan`, `simdcgan`, `classifier`). To train a single generator: `.venv/bin/python scripts/train_gan.py --config configs/simdcgan.yaml --beat-type V`.

## Results

`outputs/report/` holds `results.md`, the tables (Markdown and CSV) and the key figures:
- data and splits;
- simulator fitting quality;
- generator fidelity and privacy;
- detection on unseen patients (DS2) for every augmentation setup;
- train-on-synthetic;
- the relation to the SimGANs paper;
- supplementary studies: training reliability, warm-up generators, 10 generators per model, the Euler-loss ablation, the small-class stabilisation attempt, WGAN-GP for the small classes and beat timing as classifier input;
- deviations and limitations.

`outputs/` isn't tracked by Git; regenerate it with the commands above.

## Using SimHeart from Python (for applications)

`simheart.api` gives applications, such as the SimHeart user interface, everything they need without touching the training code. The functions return NumPy arrays and run on the CPU.

**Model bundle.** The API reads a folder made by `scripts/export_models.py` (default `exports/simheart-models/`). It contains the generator weights, the simulator presets and a sample of real validation beats. It isn't in Git (the generators are about 46 MB each), so it's shared separately. Point the API at it once:

```python
from simheart import api

api.set_model_dir("path/to/simheart-models")
api.available_models()  # which generators exist (model, class, seed)
```

**Synthetic beats** from a trained generator (`"simdcgan"` or `"dcgan"`; classes `"S"`, `"V"`, `"F"`):

```python
beats = api.generate("V", n=8, model="simdcgan", random_state=0)
beats.values  # [8, 216] amplitudes, plot against beats.time_ms (-200 ... 397 ms)
beats.synthetic  # True: always show api.SYNTHETIC_NOTICE with synthetic beats
```

**Real beats** for comparison (MIT-BIH validation patients, never used for training):

```python
real = api.real_examples("V", n=8, random_state=0)
```

**Simulator with sliders.** Each wave (P, Q, R, S, T) has an amplitude `a`, a width `b` and a position `theta_deg`:

```python
params = api.preset("V")  # typical values for the class: start the sliders here
ranges = api.slider_ranges("V")  # (low, high) per slider: plausible values for the class
params["R"]["b"] = 0.25  # e.g. widen the QRS complex
beat = api.simulate(params)  # beat.values[0] is the simulated beat
```

**Calibration and what-if.** Fit the simulator to one beat, change one parameter, and simulate again:

```python
fitted = api.calibrate(real.values[0])  # ~3 s on a CPU; fitted["r2"] = fit quality
fitted["params"]["T"]["a"] *= 2  # what if the T wave were twice as tall?
what_if = api.simulate(fitted["params"], fitted["z0"])
```

`scripts/demo_api.py` makes one figure with all of the above. It's a starting point for the interface.

**Responsible use.** Synthetic beats are research artefacts. They are not clinically validated, must not be used for diagnosis, and must never be presented as real patient data. `Beats.synthetic` and `Beats.source` say what every result is.

## Walkthrough notebook and example beats

`notebooks/walkthrough.ipynb` walks through the API above (generation next to real beats, simulation, calibration and a what-if) and shows the main result tables. It is saved with its outputs, so it can be read without running it. To run it, it needs the model bundle in `exports/simheart-models/` and the results package in `outputs/report/`. Open it from the `notebooks/` folder with the project's `.venv` as the kernel:

```bash
.venv/bin/pip install --no-cache-dir notebook   # once
.venv/bin/jupyter notebook notebooks/walkthrough.ipynb
```

`examples/` holds a small, labelled example set: 20 synthetic beats per class from the simulator, DCGAN and SimDCGAN, as CSV files in which every row is marked `synthetic=true` (see `examples/README.md`). `scripts/export_examples.py` rewrites them from the synthetic sets.

## SimHeart console (web user interface)

`frontend/` is a browser console for the digital twin. It has four modules:

1. **Monitor.** The twin running live: a sweeping ECG strip with heart rate and ectopic beats, and the model's state space in 3D (the point circling the unit circle, z lifted off it).
2. **Morphology.** The 15 wave parameters (a, b, θ for P, Q, R, S, T) as sliders, the beat split into each wave's contribution, and a dial to drag the wave angles. With the server running, the slider beat is drawn next to SimDCGAN (or DCGAN) beats of the same class.
3. **Calibrate.** Fit the twin to one beat (animated, five starting points), then try what-ifs on the fitted twin (T wave ×2, wide QRS, …).
4. **Generate.** Real beats next to DCGAN and SimDCGAN beats, with MMD, diversity and high-frequency share computed on the batch shown. **Download CSV** saves the beats shown; every row says whether it is real or synthetic and where it came from.

The simulator and the fitting run in the browser (a TypeScript port of `ecgsyn.py`, checked against the PyTorch model in `frontend/src/engine/engine.test.ts`), so modules 1 to 3 work without the server. Real beats, the generators and the fitted class presets come from the server, which wraps `simheart.api`:

```bash
.venv/bin/pip install --no-cache-dir fastapi uvicorn                # once
SIMHEART_MODEL_DIR=exports/simheart-models .venv/bin/uvicorn simheart.server:app --port 8000
```

For development and tests, use Node.js 20.x, 22.x, or 24 and newer. In a second terminal, run:

```bash
cd frontend
npm ci
npm run dev      # http://localhost:5173, forwards /api to port 8000
npm test         # simulator parity and gradient checks
```

`npm run build` writes `frontend/dist/`; the server then also serves the console itself at http://localhost:8000.

### Generate new ECG patterns

- **From an ECG beat:** open **Calibrate**, choose a bundled MIT-BIH validation beat or import a single-column CSV of a prepared beat in mV. The CSV needs 216 numeric rows at 360 Hz, with the R peak at row 73 (sample index 72). An optional first row can be named `amplitude_mv`. The console warns if the beat lacks a prominent deflection near row 73 and still lets you fit it. The browser scales imported amplitudes to simulator units and fits locally. After **Calibrate twin**, choose a scenario such as **Wide QRS** to compare the input beat, calibrated fit and synthetic what-if on the same plot.
- **From the trained models:** open **Generate**, select S, V or F, then **Resample** to draw new beats from both DCGAN and SimDCGAN. The lab compares those samples with real MIT-BIH validation beats. The trained models sample by class and the CSV is used by the simulator workflow.

## Tests

```bash
.venv/bin/pip install --no-cache-dir fastapi uvicorn httpx   # once; the server tests need them
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
```

Without FastAPI and httpx, the server tests are skipped (pytest lists them as skipped), and
the dataset count tests are skipped until `scripts/prepare_data.py` has run.

## Data source

Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng in Med and Biol 20(3):45-50 (2001). Distributed by [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) (Goldberger et al., 2000) under the Open Data Commons Attribution License.

## Citations

- **Method.** Golany T, Freedman D, Radinsky K. *SimGANs: Simulator-Based Generative Adversarial Networks for ECG Synthesis to Improve Deep ECG Classification.* ICML, PMLR 119:3597-3606 (2020).
- **Heart model.** McSharry PE, Clifford GD, Tarassenko L, Smith LA. *A dynamical model for generating synthetic electrocardiogram signals.* IEEE Trans Biomed Eng 50(3):289-294 (2003).
- **Patient split.** de Chazal P, O'Dwyer M, Reilly RB. *Automatic classification of heartbeats using ECG morphology and heartbeat interval features.* IEEE Trans Biomed Eng 51(7):1196-1206 (2004).
- **Classifier.** Kachuee M, Fazeli S, Sarrafzadeh M. *ECG Heartbeat Classification: A Deep Transferable Representation.* IEEE ICHI, 443-444 (2018).
- **DCGAN.** Radford A, Metz L, Chintala S. *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.* arXiv:1511.06434 (2015).
- **Simulator validation.** Makowski D et al. *NeuroKit2: A Python toolbox for neurophysiological signal processing.* Behav Res Methods 53:1689-1696 (2021).
- **Reference code.** The SimGANs authors' code ([DreamStudioAI/sim_gan](https://github.com/DreamStudioAI/sim_gan)) was read as a reference only. SimHeart is an independent implementation; the constants and layer settings taken from it are cited where they are used.
