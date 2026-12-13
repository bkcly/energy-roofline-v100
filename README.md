# Energy roofline for AI inference phases on an NVIDIA V100

This repository holds the code, cluster job scripts, locked predictions and result tables for the report "An Energy Roofline for Transformer and Diffusion Inference Phases: Measurement and Prediction on an NVIDIA V100 GPU" (COSC 738, Khalifa University, Fall 2026). The raw measurements are attached to the release `data-v1`.

## What the study does

A GPU's power changes while it answers a request to an AI model. A language model first reads the prompt (prefill) and then writes its answer one token at a time (decode). An image model removes noise from an image over many steps (denoising) and then turns the result into pixels (VAE decoder). The study measures the energy of each of these phases on one NVIDIA V100-PCIE-32GB, for three models: Qwen2.5-1.5B-Instruct, Stable Diffusion v1.5 and PixArt-α.

It then tests whether a short formula, an energy roofline, can predict that energy from the work each phase does:

    P = min(P_s + e_tc·F_tc + e_simt·F_simt + e_b·B, P_cap)

Here P_s is a constant power, F_tc and F_simt are the FLOPs per second on the tensor cores and on the CUDA cores, B is the bytes per second moved to and from GPU memory, the e terms are energy prices, and P_cap is the GPU's power cap. The prices were fitted on small test programs only (microbenchmarks). The fit and all predictions were locked before any model's results were seen. PixArt-α was held out: it was measured only after the lock.

The formula is compared with four simple estimates of the energy of one call of a phase: the rated-power estimate (250 W multiplied by the measured time), the utilization rule, the FLOP estimate and the cap estimate (the cap multiplied by the measured time). The measure is the error of the predicted energy per call, phase by phase.

## What is in the repository

| Folder | Contents |
|---|---|
| `eroof/` | The Python package. `monitor` reads the GPU power sensor every 10 ms; `marks` writes the phase boundaries; `session` runs one cluster job; `microbench` holds the calibration programs; `counting` counts FLOPs and bytes by intercepting every PyTorch operation; `label` computes phase energies and runs the accounting checks; `roofline` fits, locks and applies the formula and the four simple estimates; `figures` draws the plots. |
| `eroof/run_*.py` | The GPU jobs: setup probe, calibration, counting, language model, diffusion models, profiler traces. |
| `analysis/` | The analysis steps, run on a laptop in the order `a1` to `a10`. The first lines of each script give its exact command. |
| `scripts/hpc/` | SLURM job files and `submit.sh`. Set your account and folders in `config.sh`. |
| `configs/` | The settings that were swept (`sweep.yaml`) and the thresholds of the accounting checks (`checks.yaml`). |
| `lock/` | The locked fit and the locked predictions, each with its SHA-256 fingerprint. |
| `results/` | The result tables behind every number, table and figure of the report and its Supporting Material. |
| `notebook/` | `reproduce.ipynb` recomputes the report's numbers, tables and figures from `results/` and checks each one against the printed value. `build_notebook.py` rebuilds and runs it. |
| `env/` | The exact package versions: `requirements-mac.lock.txt` for a laptop and `requirements-hpc-extra.txt` for the cluster. |
| `tests/` | Tests that run on a laptop CPU, with tiny random models and a simulated sensor. |

## Getting started

You need Python 3.11.

```bash
pip install -r env/requirements-mac.lock.txt
pip install -e . --no-deps
python -m pytest -q
```

To check the report's numbers, open `notebook/reproduce.ipynb` and run all cells, or run `python notebook/build_notebook.py`. The notebook stops if a recomputed number differs from the report.

To draw the figures again from the result tables:

```bash
export ER_DATA=$PWD/_data && mkdir -p _data/analysis && cp -r results/. _data/analysis/
python analysis/a7_figures.py
```

The figures are written to `_data/analysis/figures/`; `a7_figures.py` also copies them into `paper/figures/` (add `--no-copy` to skip that). Fig. 1 of the report (power over time) and the kernel-level figure need the raw traces from the release.

## Measuring again on a cluster

1. Set `ER_ACCOUNT` and `ER_USERDIR` in `scripts/hpc/config.sh`.
2. Put the same account in the `#SBATCH --account=` line of each file in `scripts/hpc/sbatch/`. `submit.sh` refuses a job whose account does not match.
3. Submit the jobs in this order: `probe`, `download`, `calibration`, `count`, `llm`, `sd15`. Submit `pixart` and `profile` only after the locks are written and committed. For example:

```bash
bash scripts/hpc/submit.sh calibration
```

4. On the laptop, run `a1_sensor.py`, then `a2_fit_lock.py --lock` (writes the roofline lock) and `a3_predict.py --lock-out` (writes the prediction locks). After the held-out measurement, run `a4_tables.py`, `a5_score.py --verify-lock`, `a6_spectra.py`, `a7_figures.py`, `a8_clip.py` (image-quality check; needs the generated images), `a9_kernels.py` and `a10_kernel_roofline.py`.

## Checking the locks

Each lock file stores a SHA-256 fingerprint of its own content and of its input files. The report gives the first 8 characters: roofline `7c1a44c6`, PixArt-α predictions `f41fb684`, Qwen and SD v1.5 predictions `24c7a352`. To check them:

```bash
python -c "from eroof.roofline import read_lock; [print(f, read_lock('lock/'+f)['lock_sha256'][:8]) for f in ('roofline_v100.json','predictions_pixart.json','predictions_seen.json')]"
```

`read_lock` stops with an error if a file was changed after it was locked. The development history that dates the locks is kept in a separate repository and is available on request.

## Data

`results/` holds the analysis outputs: the calibration blocks with their measured power, the fit reports, the phase tables, the predictions, the scores and decisions, the sensor response and the kernel-level tables. GPU identifiers and cluster node names are replaced by stable labels (`card-A`, `node-1`, ...). The lock files keep the original identifier of the calibration card, because changing it would break their fingerprints.

The raw measurements are attached to the release [`data-v1`](https://github.com/bkcly/energy-roofline-v100/releases/tag/data-v1):

| File | Size | Contents |
|---|---|---|
| `energy-roofline-v100-traces.tar.gz` | 183.4 MB | For every job: GPU power samples every 10 ms, phase marks, run tables and metadata; the setup probes; the profiler traces; the prompt pools; the dataset and model revisions. This is everything the analysis scripts read. |
| `MANIFEST.csv` | | Every file in the archive, with its size and SHA-256. |
| `SHA256SUMS` | | Checksums of the two files above. |

```bash
shasum -a 256 -c SHA256SUMS
mkdir -p _data && tar -xzf energy-roofline-v100-traces.tar.gz -C _data
export ER_DATA=$PWD/_data
```

`DATA_README.md` inside the archive describes every folder and column. Before release, GPU identifiers and node names were given the same labels as in `results/`, PCI slot addresses were removed, the profiler traces' `traceName` (a cluster temporary path) was replaced by the trace's file name, and cluster paths were removed from `downloads.json`. Nothing else was changed. The generated images and texts are not released; they are available on request.

With the unpacked traces, this command writes kernel tables identical to those in `results/`:

```bash
python analysis/a10_kernel_roofline.py --traces _data/runs/prof_qwen_11449957 _data/runs/prof_sd15_11449957 --no-copy
```

Models: Qwen2.5-1.5B-Instruct, Stable Diffusion v1.5 and PixArt-α XL-2 from Hugging Face, at the revisions recorded in the job metadata. Prompts: MS COCO captions, and Alpaca and GSM8K questions.

## Names used in the files

The result tables name each method by a column prefix. `measured_T_E_j` is the locked formula with the measured time, the main test. `roofline_E_j` and `roofline_launch_E_j` predict the time as well. `sec_` marks the second form of the formula, with a price per byte written by matrix operations. `d27_` and `d27s_` mark the two forms as first registered, with one shared price for all CUDA-core FLOPs (`d27_` is the ablation of the report). `d26_` and `nnls_` mark earlier fits, kept as labelled secondary results. The four simple estimates are `tdp_E_j` (rated-power estimate), `util_E_j` (utilization rule), `flop_E_j` (FLOP estimate) and `cap_T_E_j` (cap estimate).

Some code comments, the lock files and these prefixes use numbers from the project's design notes, which are not published. D12 is the blind protocol: the predictions are locked before any results are opened. D26 makes the power cap part of the fit. D27 lists the changes made before the lock after a review of the method; its numbered items cover the extra calibration blocks, the two forms of the formula, the time model, the shift between cards, the simple estimates, the decision rule, the reading-gap check and the short-phase rule. D28 gives the loop kernels their own price, in the fit only. D29 adds the profiler traces, and D30 is the rerun for the phase-mark check. Lower numbers (D7 to D17), mostly in the tests, refer to the first plan: the settings, the baselines, the error measure and the accounting checks.

## How to cite

If you use this code or data, please cite the report. `CITATION.cff` gives the reference, and GitHub shows it under "Cite this repository".

## License

The code is under the MIT License (`LICENSE`). The result tables and the released measurements are under CC BY 4.0 (`LICENSE-DATA.md`), which asks anyone who reuses them to credit this work.
