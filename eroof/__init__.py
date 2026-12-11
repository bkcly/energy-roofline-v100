"""eroof: phase-resolved GPU power measurement and an energy roofline.

Modules
-------
monitor     NVML sampler thread (real GPU) or a fake backend (Mac tests).
marks       Event log and forward hooks that mark phase boundaries.
session     One SLURM job's measurement session: monitor, warm-up, anchor, runs.
counting    FLOP and byte counts per phase, in software (no hardware counters).
microbench  Calibration kernels: GEMM ladder, streaming, FMA ladder, launch, square waves.
prompts     Prompt pools from COCO captions, Alpaca and GSM8K.
models      Loading the three models offline, and the sweep settings.
label       Turning raw traces plus events into labeled samples and phase energies.
roofline    Fit, lock, predict, baselines and scoring.
spectra     Step frequency, power spectra and sensor square-wave response.
"""

__version__ = "0.1.0"
