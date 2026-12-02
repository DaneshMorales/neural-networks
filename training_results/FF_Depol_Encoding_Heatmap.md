# Depolarizing target recovery by encoding

Each cell shows how many random seeds reached the target in the best observed qualifying sweep for that encoding, readout, and number of channel uses. All runs used replacement probability **p = 0.2523**. A seed is a hit when its highest recorded coherent information per channel use is at least the target minus 10⁻⁷ bits/use.

| Encoding and readout | n = 3 | n = 4 | n = 5 | n = 6 |
|:---|---:|---:|---:|---:|
| Raw, Cartesian | 0/50 | 0/50 | 0/20 | 0/20 |
| Raw, polar | 49/50† | 16/50 | 0/20 | 0/20 |
| Symmetric, polar | 11/50 | 0/50 | 0/20 | 0/20 |
| Schmidt, log-real | 50/50 | 50/50 | 19/20 | 1/20 |

An eligible sweep has 50 saved seeds and at most 100 epochs for three or four uses, or 20 saved seeds for five or six uses. The numerator is the largest hit count among those sweeps. Tied configurations are listed below. † marks a cell where every top sweep came from the earlier campaign. The network, reference count, optimizer, and budget can vary across cells, so differences in hit counts alone do not isolate an effect of encoding.

The targets for three, four, five and six uses, respectively, are 0.001059720978, 0.000854307979, 0.000731060180, 0.001059720978 bits/use. The six-use target comes from two independent three-use repetition blocks.

## Sweeps attaining the displayed count

| Encoding and readout | n = 3 | n = 4 | n = 5 | n = 6 |
|:---|:---|:---|:---|:---|
| Raw, Cartesian | M001 | M010, M014 | D001 | D002 |
| Raw, polar | E001, E003 | M011 | D003 | D004 |
| Symmetric, polar | D005 | D006 | D007 | M084, M085 |
| Schmidt, log-real | E005, E006, M007 | M033, M034 | M080 | M089, M094 |

The historical CSV identifies the earlier (E), main (M), and fresh-seed (F) sweeps. The table below identifies the new (D) sweeps. [Historical sweep statistics](FF_Seed_Statistics.csv)

## New Depol runs

The rate columns summarize the best rate achieved by each seed, in bits per channel use. The final column gives the seed and epoch of the sweep maximum.

| ID | Uses | References | Basis / readout | Hidden widths | Optimizer | Epochs | Hits | Min | Median | Max | Best seed / epoch |
|:---|---:|---:|:---|:---|:---|---:|---:|---:|---:|---:|:---|
| D005 | 3 | 1 | symmetric / polar | 6×6 | PSO (20 particles) | 100 | 11/50 | 4.81096644e-16 | 0.0009758739355 | 0.001059720978 | 9 / 42 |
| D006 | 4 | 2 | symmetric / polar | 6×6 | PSO (20 particles) | 100 | 0/50 | 3.747002708e-16 | 0.0003352609559 | 0.0004740740994 | 22 / 3 |
| D007 | 5 | 3 | symmetric / polar | 6×6 | PSO (20 particles) | 150 | 0/20 | 4.49640325e-16 | 0.0003841685182 | 0.0004944607041 | 17 / 134 |
| D001 | 5 | 3 | raw / cartesian | 6×6 | PSO (20 particles) | 150 | 0/20 | -0.001716971253 | -0.0003511733947 | -9.449932056e-05 | 15 / 148 |
| D003 | 5 | 3 | raw / polar | 6×6 | PSO (20 particles) | 150 | 0/20 | 0.000593172401 | 0.0006273848247 | 0.0006358313396 | 7 / 112 |
| D002 | 6 | 2 | raw / cartesian | 6×6 | PSO (20 particles) | 150 | 0/20 | -0.0006587419094 | -0.0001481743307 | -2.607605073e-08 | 2 / 147 |
| D004 | 6 | 2 | raw / polar | 6×6 | PSO (20 particles) | 150 | 0/20 | 0.0004619056294 | 0.0005227104812 | 0.0005298604888 | 16 / 32 |

The per-seed CSV maps each D identifier to its full configuration name, native summary, epoch history and checkpoint. The notebook contains the verified winner’s codewords for each new sweep. The epoch CSV retains epoch zero, each change in the best rate, and the last epoch. Hold each value until the next listed epoch for the same sweep and seed to reconstruct the original best-so-far curve. [Per-seed results](FF_Depol_Encoding_seeds.csv) · [Epoch curves (gzip CSV)](FF_Depol_Encoding_epochs.csv.gz) · [Configuration comparison](FF_Depol_Encoding_comparison.csv) · [Heatmap image](FF_Depol_Encoding_Heatmap.png) · [Experiment notebook](../FF_Depol_Encoding_Experiments.ipynb)
