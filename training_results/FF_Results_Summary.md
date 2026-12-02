# Feed-forward quantum codes — training results

Across 21,439 saved runs, Schmidt networks recovered the depolarizing target on every seed in selected three- and four-use sweeps, on 19 of 20 seeds at five uses, and on one seed in each of two six-use sweeps. For generalized amplitude damping (GAD), one-reference networks exceeded all 13 positive Bausch–Leditzky benchmarks recorded in this folder. They also exceeded three recorded Zhu circuit rates, all at five uses.

## Depolarizing channel

Selected Schmidt networks at replacement probability **p = 0.2523**. Each used log-real readout and as many reference qubits as system qubits. Min, median, and max summarize the best coherent information achieved by each seed, in **bits per channel use**. A hit means the unrounded rate reached the target within 10⁻⁷ bits/use or exceeded it.

| Uses | Hidden widths | Parameters | PSO particles | Epochs | Seeds | Hits | Min | Median | Max |
|---:|:---|---:|---:|---:|:---|---:|---:|---:|---:|
| 3 | 3×3×3 | 40 | 100 | 100 | 1–50 | 50/50 | 0.001059721 | 0.001059721 | 0.001059721 |
| 4 | 2×2×2 | 25 | 100 | 100 | 1–50 | 50/50 | 0.000854308 | 0.000854308 | 0.000854308 |
| 5 | 1×1×1 | 12 | 50 | 200 | 1–20 | 18/20 | 0.000635699 | 0.000731060 | 0.000731060 |
| 5 | 2×2×2 | 27 | 50 | 200 | 1–20 | 19/20 | 0.000683446 | 0.000731060 | 0.000731060 |
| 6 | 3×3 | 37 | 20 | 150 | 1–20 | 1/20 | 0.000504591 | 0.000529532 | 0.001059721 |
| 6 | 6×6 | 91 | 40 | 150 | 1–20 | 1/20 | 0.000507499 | 0.000529860 | 0.001059685 |
| 6 | 3×3 | 37 | 20 | 150 | 21–40 | 0/20 | 0.000425158 | 0.000526937 | 0.000529860 |
| 6 | 3×3 | 37 | 40 | 150 | 21–40 | 0/20 | 0.000517820 | 0.000529754 | 0.001059290 |

At six uses, the 3×3 network first reached the two-block repetition target on seed 4 at epoch 94. Its four leading system codewords were `001010`, `011001`, `100110`, and `110101`, each with probability approximately ¼. With fresh seeds 21–40, increasing the swarm to 40 particles raised the maximum to 0.001059290 bits/use. The target was 0.001059721.

In the three-use raw 6×6×6 control, the same 100-particle PSO reached the target on 45/50 seeds with polar readout and 0/50 with Cartesian readout. Median reference entropy was 1 bit for polar and 0.00096024 bits for Cartesian. For 40/50 saved Cartesian states, reference entropy alone bounded the achievable rate below the target.

## Generalized amplitude damping

These were the three settings where the best verified main-sweep network exceeded the released Zhu circuit rate by more than 10⁻¹⁰ bits/use. Each used five channel uses and one reference qubit. The final column counts seeds in the sweep that produced the listed FF maximum.

| Noise N | Damping γ | Best FF (bits/use) | Zhu circuit (bits/use) | Seeds above Zhu |
|---:|---:|---:|---:|---:|
| 0.2 | 0.41488 | 0.002541413 | 0.002536637 | 3/20 |
| 0.4 | 0.39392 | 0.002846734 | 0.002845809 | 2/20 |
| 0.5 | 0.39169 | 0.002722642 | 0.002722201 | 1/20 |

At **N = 0.2**, the follow-up compared symmetric and raw 12×12 networks on seeds 21–40, with one reference qubit, polar readout, and 800 Adam epochs. Symmetric seed 27 reached **0.002537806 bits/use** at epoch 800, exceeding Zhu on 1/20 seeds. Raw reached 0.001817133 at best and exceeded Zhu on 0/20. The median rate was within 0.00000004 bits/use of zero for both networks.

## Coverage and full statistics

The earlier runs contributed 521 saved runs, the main comparison 20,838, and the fresh-seed comparison 80. The 582 listed sweeps include four partial sweeps and one unstarted sweep. Repeated seed numbers in separate sweeps stay separate. The totals exclude 94 index entries without a matching saved run.

The CSV lists each sweep’s minimum, quartiles, median, mean, maximum, sample standard deviation, target hits, winning seed and epoch, and path to its saved summary. All results and benchmark values in this summary come from `training_results`. [Full statistics (CSV)](FF_Seed_Statistics.csv) · [Report (PDF)](FF_Results_Summary.pdf) · [LaTeX source](FF_Results_Summary.tex)

## Depolarizing encoding comparison

A further 200 random-seed runs fill the seven previously untested encoding and readout combinations at three through six uses. The combined dataset has 21,639 saved runs. The table reports target hits and the winning configuration for every cell. [Completed heatmap and sweep statistics](FF_Depol_Encoding_Heatmap.md) · [Reproducible notebook](../FF_Depol_Encoding_Experiments.ipynb)
