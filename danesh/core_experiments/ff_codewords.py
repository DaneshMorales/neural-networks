"""System-codeword extraction and comparisons for the AMATH 649 core experiments."""
from math import comb

import numpy as np


def amplitude_matrix(state):
    """Read M[r,x], with the leftmost computational bit most significant."""
    if hasattr(state, "detach"):
        state = state.detach().cpu().tolist()
    matrix = np.asarray(state, dtype=np.complex128)
    if matrix.ndim != 2 or not np.isclose(np.linalg.norm(matrix), 1, atol=1e-10, rtol=0):
        raise ValueError("Expected a normalized reference-by-system amplitude matrix.")
    return matrix


def printed_state(record):
    """Normalize the printed ket, omitting unused orthogonal reference labels."""
    entries = record["entries"]
    labels = sorted({item["reference"] for item in entries})
    matrix = np.zeros((len(labels), 2**record["n"]), dtype=np.complex128)
    for item in entries:
        matrix[labels.index(item["reference"]), int(item["system"], 2)] = complex(item["re"], item["im"])
    return matrix / np.linalg.norm(matrix)


def system_words(state):
    """Return probabilities and phase-fixed system kets, in decreasing Schmidt order."""
    matrix = amplitude_matrix(state)
    _, singular, words = np.linalg.svd(matrix, full_matrices=False)
    keep = singular > max(matrix.shape) * np.finfo(float).eps * singular[0]
    words = words[keep]
    pivot = words[np.arange(len(words)), np.abs(words).argmax(axis=1)]
    # Fix each word's arbitrary global phase. Relative complex phases remain.
    words = words * (pivot.conj() / np.abs(pivot))[:, None]
    probs = singular[keep]**2
    density = matrix.T @ matrix.conj()
    np.testing.assert_allclose(words.T @ (probs[:, None] * words.conj()), density, atol=1e-12, rtol=0)
    return probs, words


def system_fidelity(left, right):
    """Squared Uhlmann fidelity of the system inputs, allowing any reference basis."""
    a, b = amplitude_matrix(left), amplitude_matrix(right)
    return min(1.0, float(np.linalg.svd(a @ b.conj().T, compute_uv=False).sum()**2))


def system_trace_distance(left, right):
    a, b = amplitude_matrix(left), amplitude_matrix(right)
    difference = a.T @ a.conj() - b.T @ b.conj()
    return float(np.abs(np.linalg.eigvalsh(difference)).sum() / 2)


def word_terms(word, n, max_terms=4):
    """Return signed complex ket coefficients, the basis, and unprinted probability."""
    if max_terms is not None and max_terms < 1:
        raise ValueError("Set max_terms to a positive integer or None.")
    weight = np.array([value.bit_count() for value in range(2**n)])
    dicke = np.array([word[weight == j].sum() / comb(n, j)**0.5 for j in range(n+1)])
    # Switch coordinates only for genuinely symmetric vectors. Preserve phases.
    if np.linalg.norm(word - dicke[weight] / np.sqrt([comb(n, k) for k in weight])) < 1e-10:
        coefficients = dicke
        labels = [f"D{j}" for j in range(n+1)]
        basis = "Dicke"
    else:
        coefficients = word
        labels = [format(x, f"0{n}b") for x in range(2**n)]
        basis = "bits"
    order = np.argsort(-np.abs(coefficients), kind="stable")
    if max_terms is not None:
        order = [i for i in order if abs(coefficients[i]) >= .0005][:max_terms]
    terms = []
    for i in order:
        c = coefficients[i]
        re = 0.0 if abs(c.real) < .0005 else c.real
        im = 0.0 if abs(c.imag) < .0005 else c.imag
        if im:
            coefficient = f"({re:.3f}{im:+.3f}i)"
        else:
            coefficient = f"{re:.3f}"
        terms.append(f"{coefficient}|{labels[i]}⟩")
    tail = max(0.0, 1.0 - sum(abs(coefficients[i])**2 for i in order))
    return basis, " + ".join(terms).replace(" + -", " − "), tail


def depol_canonical_coordinates(state, permutation, flip):
    """Apply a system-qubit reordering (one-based indices), then the fixed XOR mask."""
    matrix = amplitude_matrix(state)
    n = len(permutation)
    if sorted(permutation) != list(range(1, n + 1)) or len(flip) != n:
        raise ValueError("Provide a qubit permutation and an n-bit mask.")
    arranged = matrix.reshape((matrix.shape[0],) + (2,)*n).transpose(0, *permutation)
    return arranged.reshape(matrix.shape)[:, np.arange(2**n) ^ int(flip, 2)]


def align_gad3_phases(target, candidate):
    """Rotate each candidate qubit by diag(1,exp(i*theta)) to match three coherences."""
    a, b = amplitude_matrix(target), amplitude_matrix(candidate)
    if a.shape[1] != 8 or b.shape[1] != 8:
        raise ValueError("These three coherence equations are for the GAD-3 anchor.")
    i, j = np.array([(3, 6), (5, 6), (7, 0)]).T
    bits = np.array([[int(k) for k in format(x, "03b")] for x in range(8)])
    phases = (a.T @ a.conj())[i, j] * (b.T @ b.conj())[i, j].conj()
    if np.min(np.abs(phases)) < 1e-12:
        raise ValueError("The target coherences are too small for this phase convention.")
    theta = np.linalg.solve(bits[i] - bits[j], np.angle(phases))
    return b * np.exp(1j * (bits @ theta)), theta


def plot_codeword_weights(records, figure_dir=None):
    """Compare total input excitation probabilities at three GAD settings.

    Each record contains n, N, source (FF, BL, or Zhu), and psi[reference, system].
    FF records use the selected width-six model. For Zhu, prefer reference
    dimension two, then three. The reference may be compressed for BL.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    def occupations(state, n):
        psi = np.asarray(state, dtype=np.complex128)
        if psi.ndim != 2 or psi.shape[1] != 2**n or not np.isfinite(psi).all():
            raise ValueError(f"Expected a finite reference × {2**n} amplitude matrix.")
        norm = np.linalg.norm(psi)
        if norm == 0:
            raise ValueError("The input has zero norm.")
        psi = psi / norm
        _, singular, words = np.linalg.svd(psi, full_matrices=False)
        # words[j,x] is the amplitude of logical word j on system string x.
        # Summing the weighted probabilities cancels any Schmidt-basis choice.
        system_prob = (singular**2) @ (np.abs(words)**2)
        np.testing.assert_allclose(system_prob, (np.abs(psi)**2).sum(axis=0), atol=2e-13, rtol=1e-12)
        hamming = np.array([i.bit_count() for i in range(2**n)])
        return np.bincount(hamming, weights=system_prob, minlength=n + 1)

    def tv_label(left, right):
        distance = 0.5 * np.abs(left - right).sum()
        return "<0.001" if distance < 0.001 else f"{distance:.3f}"

    anchors = [(3, 0.1), (4, 0.1), (5, 0.2)]
    records = list(records)
    panels = []
    for n, bath in anchors:
        matches = [r for r in records if r["n"] == n and np.isclose(r["N"], bath, rtol=0, atol=1e-10)]
        profiles = {}
        for source in ("FF", "BL", "Zhu"):
            candidates = [r for r in matches if r["source"] == source]
            if source == "FF":
                candidates = [r for r in candidates if r.get("width", 6) == 6]
            if source == "Zhu" and candidates:
                dims = [int(r.get("ref_dim", np.asarray(r["psi"]).shape[0])) for r in candidates]
                chosen = min(dims, key=lambda d: (d != 2, d != 3, d))
                candidates = [r for r, dim in zip(candidates, dims) if dim == chosen]
                label = f"Zhu et al. ($|R|={chosen}$)"
            else:
                label = {"FF": "Width-6 symmetric FF", "BL": "Bausch–Leditzky (BL)"}.get(source, source)
            if len(candidates) > 1:
                raise ValueError(f"Multiple selected {source} states for n={n}, N={bath}.")
            if candidates:
                profiles[source] = (label, occupations(candidates[0]["psi"], n))
        if "FF" not in profiles:
            raise ValueError(f"Missing the width-6 FF state for n={n}, N={bath}.")
        panels.append(profiles)

    colors = {"FF": "#00756E", "BL": "#656F7F", "Zhu": "#AD542A"}
    styles = {
        "font.family": "DejaVu Sans", "font.size": 12, "figure.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "figure.dpi": 110,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.edgecolor": "#A8B7BC", "xtick.color": "#344B56", "ytick.color": "#344B56",
        "axes.labelcolor": "#263B46", "text.color": "#142E37",
    }
    with plt.rc_context(styles):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.6), sharey=True)
        fig.subplots_adjust(left=.076, right=.974, top=.68, bottom=.285, wspace=.20)
        fig.text(.044, .955, "Total excitation-weight distributions at three GAD settings",
                 fontsize=20, fontweight="bold", va="top")
        fig.text(.044, .866,
                 "Bar height is the probability of finding w excited system qubits in a computational-basis measurement of the input.",
                 fontsize=12, va="top")
        legend = {}
        for axis, (n, bath), profiles in zip(axes, anchors, panels):
            x = np.arange(n + 1)
            width = .77 / len(profiles)
            for j, (source, (label, probs)) in enumerate(profiles.items()):
                position = x + (j - (len(profiles) - 1) / 2) * width
                axis.bar(position, probs, width=.90 * width, color=colors[source], zorder=2)
                legend.setdefault(label, Patch(facecolor=colors[source], label=label))
            axis.set_title(f"{n} uses   ·   N = {bath:.1f}", loc="left", pad=10, fontsize=14, fontweight="bold")
            axis.set_xticks(x)
            axis.set_xlim(-.54, n + .54)
            axis.set_xlabel(r"Excited system qubits $w$", labelpad=4)
            axis.grid(axis="y", color="#DEE5E7", linewidth=.8)
            axis.tick_params(axis="x", length=3, pad=4)
            distances = [f"{source}  {tv_label(profiles['FF'][1], profiles[source][1])}"
                         if source in profiles else f"{source}  unavailable" for source in ("BL", "Zhu")]
            axis.text(.5, -.37, "    ·    ".join(distances), ha="center", va="top", transform=axis.transAxes,
                      fontsize=11, color="#28434C", fontweight="bold")
        ymax = max(p.max() for profiles in panels for _, p in profiles.values())
        step = .2 if ymax > .60 else .1
        ceiling = min(1., np.ceil(ymax / step) * step)
        axes[0].set_ylim(0, ceiling * 1.055)
        axes[0].set_yticks(np.arange(0, ceiling + step / 2, step))
        axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axes[0].set_ylabel("Input probability")
        fig.legend(handles=list(legend.values()), loc="upper left", bbox_to_anchor=(.043, .809),
                   ncol=len(legend), frameon=False, borderaxespad=0, handlelength=1.4, columnspacing=1.9)
        fig.text(.044, .080, "Numbers below each panel give total-variation distance from the FF excitation distribution (0 = identical).",
                 fontsize=11.5)
        fig.text(.044, .031, "Each bar sums over all Schmidt codewords and all strings of weight w. Relative phases and structure within each weight class require the full codewords.",
                 fontsize=10.6, color="#425A64")
        if figure_dir is not None:
            output = Path(figure_dir)
            output.mkdir(parents=True, exist_ok=True)
            fig.savefig(output / "gad_codeword_structure.png", dpi=300)
            fig.savefig(output / "gad_codeword_structure.pdf")
        plt.show()


def gad_reference_records(literature, n, bath, zhu_dimension=2):
    """Collect matching public states. Keep the actual selected reference dimension."""
    if zhu_dimension not in (2, 3):
        raise ValueError("Choose Zhu reference dimension 2 or 3.")
    records, notes = [], []
    bl = literature["bausch_leditzky"]["gad"].get(f"GAD-{n}-N{bath:.1f}")
    if bl is None:
        notes.append("BL did not publish a positive neural-code state at this setting.")
    else:
        records.append(dict(label="Bausch–Leditzky", source="BL", psi=printed_state(bl),
                            reported=bl["reported_rate"], expected=bl["literal_rate"]))
        if abs(bl["literal_rate"] - bl["reported_rate"]) > 1e-6:
            notes.append(f"BL's table reports {bl['reported_rate']:.8f} bits/use. Its normalized "
                         f"printed amplitudes give {bl['literal_rate']:.8f} bits/use. "
                         "The displayed words come from the printed amplitudes.")
    candidates = {r["reference_dim"]: r for r in literature["zhu"]["states"]
                  if r["n"] == n and r["N"] == bath}
    if not candidates:
        notes.append("No matching Zhu circuit is in the release at this setting.")
        return records, notes
    dim = zhu_dimension if zhu_dimension in candidates else min(candidates)
    if dim != zhu_dimension:
        missing = next(r for r in literature["zhu"]["unavailable"]
                       if (r["n"], r["N"], r["reference_dim"]) == (n, bath, zhu_dimension))
        notes.append(f"Zhu reports {missing['reported_rate']:.8f} bits/use at |R|={zhu_dimension}. "
                     f"The pinned release supplies |R|={dim} at this point; "
                     "the displayed codewords and rescored rate are from that release.")
    zhu = candidates[dim]
    records.append(dict(label=f"Zhu (|R|={dim})", source="Zhu", ref_dim=dim,
                        psi=np.array(zhu["real"]) + 1j*np.array(zhu["imag"]),
                        expected=zhu["rescored_rate"], reported=zhu["reported_rate"]))
    return records, notes


def plot_anchor_codewords(records, figure_dir=None):
    """Plot the two leading normalized Schmidt words for four three-use GAD states.

    Supply records in display order, each with a compact label, psi[R,8] and
    a per-use rate. The reference is the first index. In an SVD of this matrix
    the rows of Vh are amplitudes of the system words themselves.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    records = list(records)
    if len(records) != 4:
        raise ValueError("Provide the four anchor states in display order.")
    occupation, mixture = [], []
    for record in records:
        psi = np.asarray(record["psi"], dtype=np.complex128)
        if psi.ndim != 2 or psi.shape[1] != 8 or psi.shape[0] < 2 or not np.isfinite(psi).all():
            raise ValueError("Each three-use input must have a finite amplitude matrix of shape [R, 8].")
        norm = np.linalg.norm(psi)
        if norm == 0:
            raise ValueError("The supplied state has zero norm.")
        _, values, words = np.linalg.svd(psi / norm, full_matrices=False)
        if values[1] <= 1e-12:
            raise ValueError("The input contains fewer than two occupied Schmidt words.")
        occupation.extend(np.abs(words[:2])**2)
        mixture.extend(values[:2]**2)
    occupation = np.asarray(occupation)
    np.testing.assert_allclose(occupation.sum(axis=1), 1, atol=2e-13, rtol=0)
    ink, secondary = "#142E37", "#455D66"
    cmap = LinearSegmentedColormap.from_list(
        "codeword_occupancy", ["#F0F4F3", "#CCE7DE", "#81C2AF", "#328E7F", "#075E5A", "#143F43"]
    )
    style = {"font.family": "DejaVu Sans", "font.size": 12, "text.color": ink,
             "figure.dpi": 110, "figure.facecolor": "white", "savefig.facecolor": "white", "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(12.4, 6.5))
        gs = fig.add_gridspec(1, 3, left=.045, right=.965, bottom=.185, top=.73,
                              width_ratios=(2.20, 1.52, 6.65), wspace=.02)
        source_axis, word_axis, ax = [fig.add_subplot(gs[0, i]) for i in range(3)]
        fig.text(.045, .965, "The two leading Schmidt codewords at three GAD uses",
                 va="top", fontsize=20, fontweight="bold")
        fig.text(.045, .879,
                 "At N = 0.1 and γ = 0.44035, each row gives the computational-basis probabilities of one normalized system word.",
                 va="top", fontsize=12)
        for a in (source_axis, word_axis):
            a.set(xlim=(0, 1), ylim=(7.5, -.5))
            a.axis("off")
        for g, record in enumerate(records):
            source_axis.text(0, 2*g + .20, record["label"], va="center", fontsize=12.6, fontweight="bold")
            source_axis.text(0, 2*g + .79, f"{float(record['rate']):.8f} bits/use",
                             va="center", fontsize=10.8, color=secondary)
            for j in range(2):
                row = 2*g + j
                word_axis.text(.03, row, f"c{('₁','₂')[j]}    {100 * mixture[row]:.2f}%",
                               va="center", fontsize=11.7, color=ink)
        source_axis.text(0, 1.057, "Input and rate", transform=source_axis.transAxes,
                         fontsize=11.7, fontweight="bold")
        word_axis.text(.03, 1.057, "Word · mixture", transform=word_axis.transAxes,
                       fontsize=11.7, fontweight="bold")
        im = ax.imshow(occupation, vmin=0, vmax=1, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(8), labels=[f"{x:03b}" for x in range(8)])
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=6, labelsize=12, colors=ink)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        for x in np.arange(.5, 7, 1):
            ax.axvline(x, color="white", linewidth=1)
        for y in np.arange(.5, 7, 1):
            ax.axhline(y, color="white", linewidth=1)
        for y in (1.5, 3.5, 5.5):
            for a in (source_axis, word_axis, ax):
                a.axhline(y, color="white" if a is ax else "#DDE5E5", linewidth=3 if a is ax else .8)
        for y, probs in enumerate(occupation):
            for x, prob in enumerate(probs):
                if prob >= .001:
                    ax.text(x, y, f"{prob * 100:.1f}", ha="center", va="center", fontsize=12.2,
                            color="white" if prob >= .59 else ink, fontweight="bold" if prob > .25 else "normal")
        legend_axis = fig.add_axes([.045, .086, .13, .025])
        bar = fig.colorbar(im, cax=legend_axis, orientation="horizontal", ticks=(0, .5, 1))
        bar.ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        bar.ax.tick_params(length=0, pad=2, labelsize=9.8, colors=secondary)
        bar.outline.set_visible(False)
        fig.text(.205, .095, "Numbers in cells give |cⱼ(x)|² in percent for entries ≥ 0.1%. The mixture column gives each word’s Schmidt probability.",
                 va="center", fontsize=10.8, color=secondary)
        fig.text(.205, .051, "Complex coefficients in the notebook retain the relative phases between basis states.",
                 va="center", fontsize=10.8, color=secondary)
        if figure_dir is not None:
            output = Path(figure_dir)
            output.mkdir(parents=True, exist_ok=True)
            fig.savefig(output / "gad3_codewords.png", dpi=300)
            fig.savefig(output / "gad3_codewords.pdf")
        plt.show()
