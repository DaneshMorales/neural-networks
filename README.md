# Quantum codes from feed-forward neural networks

AMATH 649 final project, Fall 2026. The experiment notebooks train feed-forward neural states to maximize coherent information per use of the depolarizing and generalized amplitude-damping channels. Across the initial 21,439 saved runs, the experiments measured both the best code found and how often a random seed recovered it. [Results summary](training_results/FF_Results_Summary.md) · [Full report (PDF)](training_results/FF_Results_Summary.pdf)

The completed Depol encoding comparison adds 200 random-seed runs, bringing the total to **21,639**. It includes success counts for all 16 combinations of encoding, readout, and block length. [Completed heatmap and sweep statistics](training_results/FF_Depol_Encoding_Heatmap.md) · [Additional epoch curves](training_results/FF_Depol_Encoding_epochs.csv.gz)

## Reproduce a result

1. Use Python 3.11 and install the recorded kernel dependencies with `python -m pip install -r requirements.txt`.
2. From the repository root, open one of the experiment notebooks in Jupyter or VS Code and select this Python environment as the kernel.
3. Run one titled experiment cell. Each cell defines its channel, architecture, readout, optimizer, and seeds. To try a single seed, narrow the cell’s `seeds` range before running it. The cell prints the best coherent information and displays its codewords. New checkpoints and epoch logs are written under `training_results/`.

| Notebook | Contents |
|---|---|
| [Course notebook](AMATH_649_Final_Project.ipynb) | Quantum-channel definitions and the project introduction |
| [Depolarizing and GAD experiments](FF_Depol_GAD_Experiments.ipynb) | Main sweeps over network sizes, encodings, readouts, and optimizers |
| [Fresh-seed comparisons](FF_Followup_Experiments.ipynb) | Seeds 21–40 for five-use GAD and six-use depolarizing noise |
| [Depolarizing encoding comparisons](FF_Depol_Encoding_Experiments.ipynb) | Seven additional sweeps with their measured hit rates and verified codewords |

## Read the saved data

The statistics CSV has one row per sweep. It records the architecture and hyperparameters, minimum, quartiles, median, mean, maximum, sample standard deviation, target hits, and winning seed and epoch. Rates are in bits per channel use. The path to a winning checkpoint or run summary refers to the full local archive. [Sweep statistics](training_results/FF_Seed_Statistics.csv)

To plot a convergence curve, select a `sweep_id` and `seed` in the compressed epoch CSV. The `sweep_id` matches `id` in the statistics CSV. The file records epoch zero, every increase in the best-so-far rate, and the final epoch. Plot `best_rate_bits_per_use` against `epoch` as a step curve and hold each value until the next recorded epoch. This reconstructs all 3,387,689 saved best-so-far epoch observations across the 21,439 runs. [Epoch curves (gzip CSV)](training_results/FF_Best_Rate_By_Epoch.csv.gz)

The comparison files include the benchmark values used for the paper comparisons. The report distinguishes the main sweeps from the follow-up seeds. [Main comparison](training_results/FF_Depol_GAD_comparison.csv) · [Follow-up comparison](training_results/FF_Followup_comparison.csv)

## Implementation

The experiment cells use the project’s model and optimizer factory. The model constructs raw, Schmidt, or symmetric states. The factory selects Adam, particle swarm optimization, or the Bees Algorithm. The Schmidt and symmetric scorers exploit the structure of those states when evaluating coherent information. [Model](models/nn_state.py) · [Optimizer factory](optimizer/factory.py) · [Schmidt scorer](utils/schmidt_scoring.py) · [Symmetric scorer](utils/symmetric_scoring.py)

## Generative AI use

OpenAI Codex assisted with configuring and running the feed-forward sweeps, checking saved results, calculating summary statistics, and preparing the reports and compact data files.
