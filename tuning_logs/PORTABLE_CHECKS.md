# Portable RBM checks

This bundle contains the frozen model/optimizer/CI code, the 11 best saved m/n states, and resource/check scripts. Full training histories stay in the original tuning_logs/trials folder and are not bundled.

Use Python 3.11 with Torch 2.0.1, QuCumber 1.3.3, NumPy 1.26.4, Matplotlib and psutil. Exact installed versions are recorded in resources/environment_packages.json. The commands below use a POSIX shell.

From the extracted portable_checks folder:

```sh
export PYTHONPATH="$PWD/source_snapshot:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
mkdir machine_probe_01
export MPLCONFIGDIR="$PWD/machine_probe_01/matplotlib"
python verify_evaluators.py --output machine_probe_01/evaluator_verification.json
python resource_probe.py --output machine_probe_01 --max-n 10 --max-memory-gib 2 --timeout 60
python validate_saved.py checkpoints/m1_n5/witness.pt --output recheck
```

Choose a new output name for another run. Read RESOURCE_ESTIMATION.md for formulas, measured costs, and how to confirm whole optimizer updates. In this bundle, use the PYTHONPATH above instead of the original-repository path example. Do not extend n until the preceding case's memory/time measurements justify it.

Checkpoint metadata and training_pipeline.json retain original paths for provenance. Rechecking weights and estimating resources do not need those paths. Adjust them before replaying a training pipeline elsewhere.

Local portability verification removed the original repository from the import path and rechecked the n=5 and n=9 exports successfully. That verifies this file bundle locally; repeat numerical/resource checks on the destination machine.
