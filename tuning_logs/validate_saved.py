"""Refine and independently check saved positive-CI states without training.

Example: python validate_saved.py trials/<id>/witness.pt --output validation
Original files are retained. The new p bracket uses fixed weights, CI>=1e-7
bits and width<=1e-8. CI and derivative checks are reported separately.
"""

# ruff: noqa: E402
# Load frozen study sources before importing project modules.

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source_snapshot"))

import torch

from models.nn_state import Model
from objectives import compute_ci, local_output
from trial_worker import save_torch, threshold_witness, write_json
from utils.algebra import mergeTensor


def validate(path, output, *, margin=1e-7, tolerance=1e-8):
    started = time.perf_counter()
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = Model(saved["problem"])
    result, calls = threshold_witness(
        model, saved["position"], margin, tolerance=tolerance
    )
    if result is None:
        raise ValueError(f"No accepted positive CI remains for {path}")
    p = result["threshold_p"]
    model.problemConfig["p"] = p
    with torch.no_grad():
        independent = float(compute_ci(model, "local_kraus"))
        joint = (
            float(compute_ci(model, "joint")) if model.problemConfig["n"] <= 5 else None
        )
        psi = model.getState()
        reference_eigenvalues = torch.linalg.svdvals(psi).square()
        positive = reference_eigenvalues[reference_eigenvalues > 0]
        reference_entropy = float(-(positive * positive.log2()).sum())
        state_tensor = psi.reshape(
            [2] * (model.problemConfig["m"] + model.problemConfig["n"])
        )
        local_entropies = []
        for qubit in range(state_tensor.ndim):
            matrix = state_tensor.movedim(qubit, 0).reshape(2, -1)
            spectrum = torch.linalg.eigvalsh(matrix @ matrix.conj().T).clamp_min(0)
            positive_local = spectrum[spectrum > 0]
            local_entropies.append(
                float(-(positive_local * positive_local.log2()).sum())
            )
        probabilities = psi.abs().square()
        top_two_mass = float(probabilities.flatten().topk(2).values.sum())
        dominant = probabilities.argmax(dim=1)
        dominant_distance = (
            (int(dominant[0]) ^ int(dominant[1])).bit_count()
            if model.problemConfig["m"] == 1
            else None
        )
        density = mergeTensor(local_output(psi, p, model.problemConfig["n"]))
        state_norm = float(torch.linalg.vector_norm(psi))
        trace = density.trace()
        hermitian = float((density - density.conj().T).abs().max())
        smallest = float(torch.linalg.eigvalsh((density + density.conj().T) / 2).min())
        h = 1e-6
        model.problemConfig["p"] = p + h
        high = float(compute_ci(model))
        model.problemConfig["p"] = p - h
        low = float(compute_ci(model))
    noise = torch.tensor(p, dtype=torch.float64, requires_grad=True)
    model.problemConfig["p"] = noise
    (gradient,) = torch.autograd.grad(compute_ci(model), noise)
    slope = float(gradient.detach())
    fd = (high - low) / (2 * h)
    verified = (
        independent >= margin - 1e-10
        and abs(independent - result["threshold_ci"]) < 1e-9
        and abs(state_norm - 1) < 1e-10
        and abs(float(trace.real) - 1) < 1e-10
        and abs(float(trace.imag)) < 1e-10
        and hermitian < 1e-10
        and smallest > -1e-10
        and (joint is None or abs(joint - independent) < 1e-9)
    )
    source = saved.get("source_trial", path.parent.name)
    problem = dict(saved["problem"], p=p)
    result.update(
        problem=problem,
        source_trial=source,
        source_path=str(path.resolve()),
        original_threshold_p=saved["threshold_p"],
        independent_ci=independent,
        joint_ci=joint,
        state_norm=state_norm,
        reference_entropy_bits=reference_entropy,
        local_qubit_entropies_bits=local_entropies,
        local_qubit_order="reference bits, then input bits",
        top_two_basis_probability_mass=top_two_mass,
        dominant_input_hamming_distance=dominant_distance,
        reference_eigenvalues=reference_eigenvalues.tolist(),
        reference_numerical_rank=int((reference_eigenvalues > 1e-8).sum()),
        reference_rank_tolerance=1e-8,
        reference_mass_beyond_two=float(reference_eigenvalues[2:].sum()),
        maximum_parameter_magnitude=float(saved["position"].abs().max()),
        trace_real=float(trace.real),
        trace_imag=float(trace.imag),
        hermitian_error=hermitian,
        min_eigenvalue=smallest,
        verified=verified,
        dci_dp=slope,
        p_gradient_finite_difference=fd,
        p_gradient_error=abs(slope - fd),
        gradient_verified=abs(slope - fd) < 1e-4,
        checked_utc=datetime.now(timezone.utc).isoformat(),
        validation_seconds=time.perf_counter() - started,
        bracket_tolerance=tolerance,
        ci_margin_bits=margin,
        bracketing_calls=calls,
    )
    destination = output / source
    destination.mkdir(parents=True, exist_ok=True)
    save_torch(destination / "witness.pt", result)
    metadata = {key: value for key, value in result.items() if key != "position"}
    write_json(destination / "witness.json", metadata)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "validation")
    parser.add_argument("--tolerance", type=float, default=1e-8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = [
        validate(path, args.output, tolerance=args.tolerance) for path in args.paths
    ]
    print(
        json.dumps(
            [
                dict(
                    source=r["source_trial"],
                    p=r["threshold_p"],
                    ci=r["threshold_ci"],
                    verified=r["verified"],
                    gradient_verified=r["gradient_verified"],
                )
                for r in results
            ]
        ),
        flush=True,
    )
