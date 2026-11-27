"""Train a QuCumber RBM to maximize coherent information with Bees, PSO, or Adam.

``CITrainer(..., optimizer='bees', hyperparams={...})`` owns the channel,
parameter adapter, optimizer, and histories. ``train()`` performs one optimizer
iteration; ``train(epochs=100)`` performs 100 more. A loss is always negative CI.
Changing p starts a new objective segment, preserving the older history.

Bees requires bees_algorithm 2.x; PSO uses torch_pso. Only the selected backend
is imported. Returned arrays are independent snapshots, suitable for analysis.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import math
import time
from typing import Callable

import numpy as np
import torch

from .algebra import inputLabels, tensorPower
from .channels import getDepolKraus
from .entropies import coherentInformation
from .rbm_state import test_simpleRBM


def _stats(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return None
    return dict(zip(
        ("min", "q25", "median", "q75", "max", "mean", "std"),
        [*np.quantile(values, [0, .25, .5, .75, 1]).tolist(),
         float(values.mean()), float(values.std())],
    ))


class CITrainer:
    """Configure a CI experiment and train with a common optimizer interface.

    Args:
        m, n, dR, dA: Reference/input subsystem sizes and local dimensions.
        nh: Hidden units in EACH amplitude/phase RBM (default: twice nv).
        p: Channel parameter; the default channel is getDepolKraus.
        optimizer: 'bees', 'pso', or 'adam'.
        hyperparams: Backend settings. Bees additionally accepts lower_bound,
            upper_bound, initial_ngh; PSO accepts torch_pso constructor keywords.
            Adam accepts torch.optim.Adam keywords (default lr=1e-2).
        kraus_generator: Callable accepting a scalar torch.Tensor p and returning
            [n_kraus, dB, dA]. Preserve autograd to support analytic dCI/dp.
        p_bounds: Valid p interval; defaults to [0, 1/3] for getDepolKraus only.
        model, parameters: Optional existing QuCumber state and selected tensors.
        track_p_grad: Record fixed-weight dCI/dp at each history checkpoint.
        record_parameters: Save parameter/velocity/gradient arrays in histories.
        record_evaluations: Save EVERY evaluated score, including discarded bees.
        continuation: Optional ci_continuation.ContinuationConfig or dictionary.
            Checks a same-p CI-gain window after every optimizer step.

    ``history`` contains initial, epoch, and p_update checkpoints. ``population``
    is None for Adam. ``best_ci`` is best within the CURRENT p segment; scores
    from different channel parameters are never ranked against one another.
    """

    def __init__(self, *, m=1, n=5, dR=2, dA=2, nh=None, p=.0633,
                 encoding="d-ary", optimizer="bees", hyperparams=None,
                 kraus_generator: Callable | None = None, p_bounds=None,
                 model=None, parameters=None, seed=42, track_p_grad=True,
                 record_parameters=True, record_evaluations=True, continuation=None):
        for name, value, minimum in (("m", m, 0), ("n", n, 1),
                                      ("dR", dR, 2), ("dA", dA, 2)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        self.m, self.n, self.dR, self.dA = m, n, dR, dA
        self.encoding, self.seed = encoding, int(seed)
        if encoding not in {"d-ary", "bitstring", "one-hot"}:
            raise ValueError("encoding must be 'd-ary', 'bitstring', or 'one-hot'.")
        self.labels = inputLabels(m, n, dR=dR, dA=dA, encoding=encoding)
        self.nv = self.labels.shape[-1]
        self.nh = 2 * self.nv if nh is None else nh
        if not isinstance(self.nh, int) or self.nh < 1:
            raise ValueError("nh must be a positive integer.")
        self.optimizer_name = str(optimizer).lower()
        if self.optimizer_name not in {"bees", "pso", "adam"}:
            raise ValueError("optimizer must be 'bees', 'pso', or 'adam'.")
        self.hyperparams = deepcopy(dict(hyperparams or {}))
        self.kraus_generator = kraus_generator or getDepolKraus
        if self.kraus_generator is getDepolKraus and dA != 2:
            raise ValueError("getDepolKraus is a qubit channel; supply kraus_generator for dA != 2.")
        self.p_bounds = (0., 1. / 3.) if p_bounds is None and self.kraus_generator is getDepolKraus else p_bounds
        if self.p_bounds is not None:
            lo, hi = map(float, self.p_bounds)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError("p_bounds must be a finite, increasing pair.")
            self.p_bounds = (lo, hi)
        self.track_p_grad = bool(track_p_grad)
        self.record_parameters = bool(record_parameters)
        self.record_evaluations = bool(record_evaluations)
        if model is None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                model = test_simpleRBM(self.labels, nh=self.nh)
        self.model = model
        if any(getattr(model, prefix).num_visible != self.nv for prefix in ("rbm_am", "rbm_ph")):
            raise ValueError("The supplied model's visible units do not match the configured labels.")
        if nh is None:
            self.nh = model.rbm_am.num_hidden
        if any(getattr(model, prefix).num_hidden != self.nh for prefix in ("rbm_am", "rbm_ph")):
            raise ValueError("nh must match both RBMs in the supplied model.")
        all_named = [
            (f"{prefix}.{name}", tensor)
            for prefix in ("rbm_am", "rbm_ph")
            for name, tensor in getattr(model, prefix).named_parameters()
        ]
        self.parameters = list(parameters) if parameters is not None else [t for _, t in all_named]
        if not self.parameters or any(not p.is_floating_point() or not p.is_leaf for p in self.parameters):
            raise ValueError("parameters must be a nonempty list of floating-point leaf tensors.")
        if len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError("The same parameter tensor was provided more than once.")
        model_ids = {id(t) for _, t in all_named}
        if any(id(p) not in model_ids for p in self.parameters):
            raise ValueError("Pass original model tensors, not clones or detached replacements.")
        self.device = self.parameters[0].device
        if any(p.device != self.device for p in self.parameters):
            raise ValueError("Selected tensors must reside on the same device.")
        self.labels = self.labels.to(self.device)
        for prefix in ("rbm_am", "rbm_ph"):
            getattr(model, prefix).eval()
        names = {id(t): name for name, t in all_named}
        self.parameter_info = [
            {"name": names[id(t)], "shape": tuple(t.shape), "size": t.numel(),
             "dtype": str(t.dtype), "device": str(t.device)}
            for t in self.parameters
        ]
        self.num_parameters = sum(t.numel() for t in self.parameters)
        self._cuda_devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=self._cuda_devices):
            torch.manual_seed(self.seed)
            self._rng_state = torch.get_rng_state()
            self._cuda_rng = {d: torch.cuda.get_rng_state(d) for d in self._cuda_devices}
        self.history, self.evaluations, self.events = [], [], []
        self.continuation_history = []
        self._continuation_controller = None
        self.epoch = self.segment = self.evaluation_count = 0
        self._evaluation_epoch = 0
        self._phase = "initialization"
        self._optimizer_dirty = False
        self._population_ci = np.empty(0)
        # Keep plot scores independently of the optional, much larger raw log.
        self._batch_candidate_ci = []
        self._bee_member_ids = {}
        self._pending_bee_ids = {}
        self._bee_id_counter = 0
        self._started = time.perf_counter()
        self._best_ci = -math.inf
        self._best_parameters = self.pack_parameters()
        self.p = self._check_p(p)
        self.Kraus = self._make_kraus(torch.tensor(self.p, dtype=torch.float64))
        self._joint_kraus = tensorPower(self.Kraus, self.n).detach()
        self._score("baseline")
        self._build_optimizer()
        self._checkpoint("initial", gradient=None)
        if continuation is not None:
            self.configure_continuation(continuation)

    @contextmanager
    def _random_state(self):
        """Keep torch_pso's random stream local to this experiment."""
        with torch.random.fork_rng(devices=self._cuda_devices):
            torch.set_rng_state(self._rng_state)
            for d, state in self._cuda_rng.items():
                torch.cuda.set_rng_state(state, d)
            try:
                yield
            finally:
                self._rng_state = torch.get_rng_state()
                self._cuda_rng = {d: torch.cuda.get_rng_state(d) for d in self._cuda_devices}

    def _check_p(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("p must be finite.")
        if self.p_bounds is not None and not self.p_bounds[0] <= value <= self.p_bounds[1]:
            raise ValueError(f"p={value} is outside {self.p_bounds}.")
        return value

    def _make_kraus(self, p_tensor):
        kraus = torch.as_tensor(self.kraus_generator(p_tensor), device=self.device)
        if kraus.ndim != 3 or kraus.shape[-1] != self.dA or kraus.shape[0] < 1:
            raise ValueError(f"Expected Kraus operators [r, dB, {self.dA}], got {tuple(kraus.shape)}.")
        kraus = kraus.to(torch.complex128)
        if not torch.isfinite(kraus).all():
            raise ValueError("Kraus generation returned NaN or infinity; check p and its valid range.")
        completeness = (kraus.conj().transpose(-1, -2) @ kraus).sum(0)
        if not torch.allclose(completeness, torch.eye(self.dA, dtype=kraus.dtype, device=self.device),
                              rtol=1e-7, atol=1e-9):
            raise ValueError("The Kraus operators are not trace preserving (sum K†K != I).")
        return kraus

    @torch.no_grad()
    def pack_parameters(self):
        return np.concatenate([p.detach().cpu().double().reshape(-1).numpy()
                               for p in self.parameters])

    @torch.no_grad()
    def load_parameters(self, position):
        position = np.asarray(position, dtype=np.float64)
        if position.shape != (self.num_parameters,) or not np.isfinite(position).all():
            raise ValueError(f"Expected {self.num_parameters} finite coordinates.")
        offset = 0
        for p in self.parameters:
            values = torch.as_tensor(position[offset:offset + p.numel()], device=p.device, dtype=p.dtype)
            p.copy_(values.reshape(p.shape))
            offset += p.numel()

    @staticmethod
    def _groups_vector(groups):
        return np.concatenate([p.detach().cpu().double().reshape(-1).numpy()
                               for group in groups for p in group["params"]])

    def _ci_tensor(self, p_tensor=None):
        if p_tensor is None:
            psi = self._wavefunction()
            joint = self._joint_kraus
        else:
            # The p derivative holds the weights fixed, including for Adam.
            with torch.no_grad():
                psi = self._wavefunction()
            joint = tensorPower(self._make_kraus(p_tensor), self.n)
        branches = torch.einsum("kba,ra->krb", joint, psi.to(joint.dtype))
        rho = torch.einsum("krb,ksc->rsbc", branches, branches.conj())
        return coherentInformation(rho)

    def _wavefunction(self):
        # Normalize log amplitudes before exponentiating: large swarm weights
        # otherwise overflow QuCumber's unnormalized exp(-effective_energy).
        log_amplitude = -.5 * self.model.rbm_am.effective_energy(self.labels)
        amplitude = (log_amplitude - log_amplitude.amax()).exp()
        phase = self.model.phase(self.labels)
        psi = torch.polar(amplitude, phase)
        return psi / torch.linalg.vector_norm(psi)

    def _score(self, phase, *, grad=False, p_tensor=None, track_best=True):
        with torch.enable_grad() if grad else torch.no_grad():
            value = self._ci_tensor(p_tensor)
        score = float(value.detach().item())
        if not math.isfinite(score):
            raise FloatingPointError(f"Nonfinite CI during {phase}.")
        if phase == "candidate":
            self._batch_candidate_ci.append(score)
        self.evaluation_count += 1
        eval_p = self.p if p_tensor is None else float(p_tensor.detach().item())
        position = None
        if self.record_parameters or track_best:
            position = self.pack_parameters()
        if self.record_evaluations:
            record = {"evaluation": self.evaluation_count, "epoch": self._evaluation_epoch,
                      "segment": self.segment, "p": eval_p, "phase": phase,
                      "ci": score, "loss": -score}
            if self.record_parameters:
                record["parameters"] = position.copy()
            self.evaluations.append(record)
        if track_best and score > self._best_ci:
            self._best_ci, self._best_parameters = score, position.copy()
        return value

    def _fitness_bees(self, position):
        self.load_parameters(position)
        score = float(self._score(self._phase).item())
        if self._phase != "candidate":
            self._batch_candidate_ci.append(score)  # initial/restarted scouts
        return score

    def _best_groups(self):
        from torch_pso.optim.GenericPSO import clone_param_groups
        self.load_parameters(self._best_parameters)
        return clone_param_groups(self.optimizer.param_groups)

    def _build_optimizer(self):
        hp = deepcopy(self.hyperparams)
        if self.optimizer_name == "bees":
            from bees_algorithm import BeesAlgorithm, BeesParameters, SearchSpace
            lower = np.broadcast_to(hp.pop("lower_bound", -10.), (self.num_parameters,)).copy()
            upper = np.broadcast_to(hp.pop("upper_bound", 10.), (self.num_parameters,)).copy()
            ngh = np.broadcast_to(hp.pop("initial_ngh", .1), (self.num_parameters,)).copy()
            if np.any(self._best_parameters < lower) or np.any(self._best_parameters > upper):
                raise ValueError("Bees bounds must include the current model parameters.")
            space = SearchSpace(lower=lower, upper=upper, initial_ngh=ngh)
            settings = BeesParameters(**hp)
            # !!
            self.optimizer = BeesAlgorithm(self._fitness_bees, space, settings,
                                           direction="maximize", seed=self.seed + self.segment)
            self._seed_bees_best()
            self._install_bee_tracking()
            self.load_parameters(self._best_parameters)
        elif self.optimizer_name == "pso":
            from torch_pso import ParticleSwarmOptimizer
            if not isinstance(hp.get("num_particles", 100), int) or hp.get("num_particles", 100) < 1:
                raise ValueError("num_particles must be a positive integer.")
            if hp.get("min_param_value", -10.) >= hp.get("max_param_value", 10.):
                raise ValueError("min_param_value must be less than max_param_value.")
            with self._random_state():
                self.optimizer = ParticleSwarmOptimizer(self.parameters, **hp)
            self._refresh_pso(initial=True)
        else:
            for p in self.parameters:
                p.requires_grad_(True)
            hp.setdefault("lr", .01)
            if hp.get("maximize", False):
                raise ValueError("Adam minimizes -CI; leave maximize=False.")
            self.optimizer = torch.optim.Adam(self.parameters, **hp)
        self._optimizer_dirty = False

    def _seed_bees_best(self):
        # bees_algorithm 2.x exposes sites as immutable public snapshots. These
        # two private fields are isolated here for refreshing objective caches.
        from bees_algorithm.bee import Bee
        incumbent = Bee(self._best_parameters.copy(), self._best_ci,
                        self.optimizer.space.initial_ngh.copy(),
                        self.optimizer.parameters.stagnation_limit)
        self.optimizer._best = incumbent
        # A supplied/pretrained model should also receive local search, rather
        # than surviving only as an unevolved global-best snapshot.
        sites = self.optimizer._sites
        if (sites and self._best_ci > sites[-1].score and
                not any(np.array_equal(site.position, incumbent.position) for site in sites)):
            sites[-1] = incumbent.copy()
            sites.sort(key=lambda site: site.score, reverse=True)

    def _new_bee_id(self):
        name = f"site_{self._bee_id_counter}"
        self._bee_id_counter += 1
        return name

    def _sync_bee_ids(self, identities=None):
        previous = self._bee_member_ids if identities is None else identities
        self._bee_member_ids = {
            id(site): previous[id(site)] if id(site) in previous else self._new_bee_id()
            for site in self.optimizer._sites
        }
        self._pending_bee_ids = {}

    def _install_bee_tracking(self):
        # The 2.x library returns moved sites in the original site's order, then
        # ranks them together with fresh scouts. Capture that lineage before the
        # ranking; plotting by rank would connect unrelated sites across epochs.
        self._bee_member_ids = {}
        self._sync_bee_ids()
        local_searches = self.optimizer._local_searches
        def tracked_local_searches(record_foragers):
            before = list(self.optimizer._sites)
            identities = [self._bee_member_ids[id(site)] for site in before]
            moved, foragers = local_searches(record_foragers)
            self._pending_bee_ids = {
                id(new): name if old.ttl > 0 else self._new_bee_id()
                for old, name, new in zip(before, identities, moved)
            }
            return moved, foragers
        self.optimizer._local_searches = tracked_local_searches

    def _refresh_pso(self, initial=False):
        from torch_pso.optim.GenericPSO import clone_param_groups
        scores = []
        for particle in self.optimizer.particles:
            self.load_parameters(self._groups_vector(particle.position))
            current = float(self._score(self._phase).item())
            best_position = clone_param_groups(particle.position)
            best_ci = current
            if not initial:
                self.load_parameters(self._groups_vector(particle.best_known_position))
                personal = float(self._score(self._phase).item())
                if personal > best_ci:
                    best_position, best_ci = clone_param_groups(particle.best_known_position), personal
            particle.best_known_position = best_position
            particle.best_known_loss_value = torch.tensor(-best_ci, dtype=torch.float64, device=self.device)
            scores.append(current)
        self.optimizer.best_known_global_param_groups = self._best_groups()
        self.optimizer.best_known_global_loss_value = torch.tensor(-self._best_ci, dtype=torch.float64,
                                                                    device=self.device)
        self._population_ci = np.asarray(scores)
        self.load_parameters(self._best_parameters)

    def _refresh_optimizer(self):
        if self.optimizer_name == "bees":
            for site in self.optimizer._sites:
                self.load_parameters(site.position)
                site.score = float(self._score(self._phase).item())
            self.optimizer._sites.sort(key=lambda site: site.score, reverse=True)
            self._seed_bees_best()
            self._sync_bee_ids()
            self.load_parameters(self._best_parameters)
        elif self.optimizer_name == "pso":
            self._refresh_pso()
        self._optimizer_dirty = False
        if self.optimizer_name == "adam":
            self.optimizer.zero_grad(set_to_none=True)

    def _population(self):
        if self.optimizer_name == "adam":
            return None
        if self.optimizer_name == "bees":
            sites = self.optimizer.sites
            scores = np.asarray([site.score for site in sites])
            result = {"kind": "selected_sites", "ci": scores, "statistics": _stats(scores),
                      "member_ids": tuple(self._bee_member_ids[id(site)] for site in self.optimizer._sites),
                      "optimizer_best_ci": self.optimizer.best.score,
                      "neighbourhood": np.stack([site.ngh.copy() for site in self.optimizer._sites]),
                      "remaining_lives": np.asarray([site.ttl for site in self.optimizer._sites])}
            if self.record_parameters:
                result["positions"] = np.stack([site.position.copy() for site in sites])
        else:
            particles = self.optimizer.particles
            result = {"kind": "particles", "ci": self._population_ci.copy(),
                      "member_ids": tuple(f"particle_{i}" for i in range(len(particles))),
                      "statistics": _stats(self._population_ci),
                      "personal_best_ci": np.asarray([-float(p.best_known_loss_value) for p in particles]),
                      "optimizer_best_ci": -float(self.optimizer.best_known_global_loss_value)}
            if self.record_parameters:
                result.update(
                    positions=np.stack([self._groups_vector(p.position) for p in particles]),
                    velocities=np.stack([self._groups_vector(p.velocity) for p in particles]),
                    personal_best_positions=np.stack([self._groups_vector(p.best_known_position) for p in particles]),
                )
        result["loss"] = -result["ci"]
        return result

    def _adam_state(self):
        if self.optimizer_name != "adam":
            return None
        states = {}
        for info, parameter in zip(self.parameter_info, self.parameters):
            saved = {}
            for name, value in self.optimizer.state.get(parameter, {}).items():
                if torch.is_tensor(value):
                    if value.ndim == 0:
                        saved[name] = value.item()
                    elif self.record_parameters:
                        saved[name] = value.detach().cpu().numpy().copy()
                else:
                    saved[name] = deepcopy(value)
            states[info["name"]] = saved
        return {"parameter_states": states,
                "parameter_groups": [{k: deepcopy(v) for k, v in group.items() if k != "params"}
                                     for group in self.optimizer.param_groups]}

    def evaluate_p(self, p, *, parameters=None):
        """Log CI at a proposed p without changing p, caches, or optimizer state.

        parameters optionally selects a fixed weight vector. The current model
        parameters are restored even if evaluation fails. This is an objective
        evaluation (phase='p_probe'), and is included in evaluation_count.
        """
        p = self._check_p(p)
        saved = self.pack_parameters() if parameters is not None else None
        try:
            if parameters is not None:
                self.load_parameters(parameters)
            return float(self._score("p_probe", p_tensor=torch.tensor(p, dtype=torch.float64),
                                     track_best=False).item())
        finally:
            if saved is not None:
                self.load_parameters(saved)

    def p_gradient(self, method="auto", epsilon=1e-5, *, parameters=None):
        """Return partial CI/loss derivatives at the CURRENT, fixed model weights.

        'auto' tries autograd, then a finite difference for nondifferentiable
        generators or nonfinite derivatives at channel boundaries. It never
        differentiates through the optimization trajectory or changes stored p.
        parameters optionally evaluates the derivative at another fixed weight
        vector and restores the current parameters afterward.
        """
        if parameters is not None:
            saved = self.pack_parameters()
            try:
                self.load_parameters(parameters)
                return self.p_gradient(method, epsilon=epsilon)
            finally:
                self.load_parameters(saved)
        if method not in {"auto", "autograd", "finite_difference"}:
            raise ValueError("Unknown p-gradient method.")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite.")
        reason = None
        if method != "finite_difference":
            try:
                with torch.enable_grad():
                    variable = torch.tensor(self.p, dtype=torch.float64, requires_grad=True)
                    value = self._score("p_gradient", grad=True, p_tensor=variable, track_best=False)
                    if not value.requires_grad:
                        raise RuntimeError("The Kraus generator detached p from autograd.")
                    derivative, = torch.autograd.grad(value, variable, allow_unused=True)
                if derivative is None or not torch.isfinite(derivative):
                    raise RuntimeError("Autograd returned an unavailable or nonfinite derivative.")
                derivative = float(derivative)
                return {"dCI_dp": derivative, "dloss_dp": -derivative,
                        "method": "autograd", "status": "ok", "at_p": self.p}
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                reason = str(exc)
                if method == "autograd":
                    return {"dCI_dp": None, "dloss_dp": None, "method": method,
                            "status": "unavailable", "reason": reason, "at_p": self.p}
        try:
            lo, hi = self.p - epsilon, self.p + epsilon
            if self.p_bounds is not None:
                lo, hi = max(lo, self.p_bounds[0]), min(hi, self.p_bounds[1])
            if not lo < hi:
                raise ValueError("No valid finite-difference interval around p.")
            values = [float(self._score("p_gradient_fd", p_tensor=torch.tensor(value, dtype=torch.float64),
                                        track_best=False).item()) for value in (lo, hi)]
            derivative = (values[1] - values[0]) / (hi - lo)
            return {"dCI_dp": derivative, "dloss_dp": -derivative, "method": "finite_difference",
                    "status": "ok", "at_p": self.p, "interval": (lo, hi), "fallback_reason": reason}
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            return {"dCI_dp": None, "dloss_dp": None, "method": "finite_difference",
                    "status": "unavailable", "at_p": self.p, "reason": str(exc)}

    def _checkpoint(self, event, gradient=None):
        value = float(self._score("checkpoint").item())
        p_grad = self.p_gradient() if self.track_p_grad else None
        candidates = self._batch_candidate_ci.copy()
        record = {"event": event, "epoch": self.epoch, "segment": self.segment, "p": self.p,
                  "ci": value, "loss": -value, "best_ci": self._best_ci, "best_loss": -self._best_ci,
                  "evaluations": self.evaluation_count, "elapsed_seconds": time.perf_counter() - self._started,
                  "population": None if self._optimizer_dirty else self._population(),
                  "population_status": "needs_rescore" if self._optimizer_dirty else "current",
                  "candidate_ci": np.asarray(candidates),
                  "candidate_statistics": _stats(candidates), "gradient": gradient,
                  "p_gradient": p_grad, "optimizer_state": self._adam_state()}
        if self.record_parameters:
            record.update(parameters=self.pack_parameters(), best_parameters=self._best_parameters.copy())
        self.history.append(record)
        self._batch_candidate_ci.clear()
        return record

    def step(self):
        """One optimizer iteration, then an optional continuation decision.

        Returns the latest checkpoint: an epoch, or a p_update if p advanced.
        The epoch checkpoint remains in history in either case.
        """
        if self._optimizer_dirty:
            self._phase = "recovery"
            if self.optimizer_name == "adam":
                self.optimizer.state.clear()
            self._refresh_optimizer()
        self._evaluation_epoch = self.epoch + 1
        self._phase = "candidate"
        self._batch_candidate_ci.clear()
        before_epoch, before_history = self.epoch, len(self.history)
        gradient = None
        try:
            if self.optimizer_name == "bees": # !?
                self.optimizer.step()
                self._sync_bee_ids(self._pending_bee_ids)
                self.load_parameters(self._best_parameters)
            elif self.optimizer_name == "pso":
                calls, scores = 0, []
                def closure():
                    nonlocal calls
                    phase = "candidate" if calls < len(self.optimizer.particles) else "restored_best"
                    value = self._score(phase)
                    if phase == "candidate":
                        scores.append(float(value.item()))
                    calls += 1
                    return -value
                with self._random_state():
                    self.optimizer.step(closure)
                self._population_ci = np.asarray(scores)
                self.load_parameters(self._best_parameters)
            else:
                self.optimizer.zero_grad(set_to_none=True)
                value = self._score("candidate", grad=True)
                if not value.requires_grad:
                    raise RuntimeError("The objective is detached; Adam requires a differentiable CI.")
                (-value).backward()
                grads = [p.grad for p in self.parameters]
                if any(g is not None and not torch.isfinite(g).all() for g in grads):
                    raise FloatingPointError("Adam produced nonfinite gradients.")
                norms = [float(g.norm().item()) if g is not None else 0. for g in grads]
                gradient = {"norm": math.sqrt(sum(v * v for v in norms)),
                            "parameter_norms": dict(zip([p["name"] for p in self.parameter_info], norms))}
                if self.record_parameters:
                    gradient["values"] = [g.detach().cpu().numpy().copy() if g is not None else None for g in grads]
                self.optimizer.step()
            self.epoch += 1
            record = self._checkpoint("epoch", gradient=gradient)
        except BaseException as exc:
            self.epoch = before_epoch
            del self.history[before_history:]
            self.load_parameters(self._best_parameters)
            self._optimizer_dirty = True
            self.events.append({"event": "step_interrupted", "epoch": self.epoch,
                                "attempted_epoch": before_epoch + 1,
                                "exception": type(exc).__name__, "segment": self.segment, "p": self.p})
            raise
        finally:
            self._evaluation_epoch = self.epoch
        # A failed continuation must not roll back an already completed epoch.
        if self._continuation_controller is not None:
            self._continuation_controller.after_step(record)
        return self.history[-1]

    def configure_continuation(self, config):
        """Enable/reconfigure automatic p continuation, or pass None to disable.

        Reconfiguration starts a fresh gain window; existing decision logs are
        retained. Configure once when calling step()/train(1) repeatedly.
        """
        if config is None:
            self._continuation_controller = None
            self.events.append({"event": "continuation_configuration", "epoch": self.epoch,
                                "p": self.p, "config": None})
            return None
        from .ci_continuation import CIContinuation
        controller = CIContinuation(self, config)
        self._continuation_controller = controller
        self.events.append({"event": "continuation_configuration", "epoch": self.epoch,
                            "p": self.p, "config": dict(vars(controller.config))})
        return controller

    def train(self, epochs=1, *, progress=True, live_plot=False, plot_every=1, plot_config=None,
              continuation=None):
        """Run more epochs and return a snapshot of the COMPLETE experiment history.

        The live monitor updates one display instead of appending plot outputs.
        plot_config toggles convergence, samples, objective, scatter, density,
        and gradient panels. per_channel=True displays CI/n; histories stay CI.
        KeyboardInterrupt restores the best evaluated weights and returns the
        completed history with summary['interrupted']=True.
        continuation optionally enables/reconfigures the automatic p controller.
        Omit it to retain the current controller/window across train() calls.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0:
            raise ValueError("epochs must be a nonnegative integer.")
        if not isinstance(plot_every, int) or plot_every < 1:
            raise ValueError("plot_every must be a positive integer.")
        if continuation is not None:
            self.configure_continuation(continuation)
        before, interrupted = self.epoch, False
        monitor = _LiveMonitor(self, epochs, progress=progress, plot=live_plot, config=plot_config)
        try:
            for index in range(epochs):
                record = self.step()
                monitor.update(index + 1, record, draw=((index + 1) % plot_every == 0))
        except KeyboardInterrupt:
            interrupted = True
            self._checkpoint("interrupted")
        finally:
            monitor.close(self.history[-1])
        return self.result(epochs_this_call=self.epoch - before, interrupted=interrupted)

    def update_p(self, p, *, reset_optimizer=False):
        """Rebuild the channel and rescore swarm memories under a new objective.

        Default: preserve PSO velocities/personal positions, Bees patches, and
        Adam moments. reset_optimizer=True instead creates a fresh optimizer.
        A new history segment begins; older best values stay in older records.
        """
        new_p = self._check_p(p)
        if new_p == self.p:
            return deepcopy(self.history[-1])
        # Validate the new channel before changing any experiment state.
        kraus = self._make_kraus(torch.tensor(new_p, dtype=torch.float64))
        joint = tensorPower(kraus, self.n).detach()
        old_p, current, old_best = self.p, self.pack_parameters(), self._best_parameters.copy()
        with torch.no_grad():
            psi = self._wavefunction().to(joint.dtype)
            branches = torch.einsum("kba,ra->krb", joint, psi)
            preview = coherentInformation(torch.einsum("krb,ksc->rsbc", branches, branches.conj()))
            if not torch.isfinite(preview):
                raise FloatingPointError("The new channel produces a nonfinite CI.")
        self.p, self.Kraus, self._joint_kraus = new_p, kraus, joint
        self.segment += 1
        self._best_ci, self._best_parameters = float(preview.item()), current.copy()
        self._phase = "p_update"
        self._batch_candidate_ci.clear()
        event = {"event": "p_update", "epoch": self.epoch, "segment": self.segment,
                 "old_p": old_p, "p": self.p, "status": "started",
                 "optimizer_action": "reset" if reset_optimizer else "rescore"}
        self.events.append(event)
        try:
            self._score(self._phase)
            self.load_parameters(old_best)
            self._score(self._phase)
            if reset_optimizer:
                self.load_parameters(self._best_parameters)
                self._build_optimizer()
            else:
                self._refresh_optimizer()
            # Adam continues its actual trajectory unless explicitly reset.
            self.load_parameters(current if self.optimizer_name == "adam" and not reset_optimizer
                                 else self._best_parameters)
        except BaseException as exc:
            self.load_parameters(self._best_parameters)
            self._optimizer_dirty = True
            event["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            event["exception"] = type(exc).__name__
            self._checkpoint("p_update_" + event["status"])
            raise
        event["status"] = "completed"
        record = self._checkpoint("p_update")
        if self._continuation_controller is not None:
            self._continuation_controller.on_p_update(record)
        return deepcopy(record)

    def restore_best(self):
        """Load the best weights for the current p; reset Adam moments on rewind."""
        self.load_parameters(self._best_parameters)
        if self.optimizer_name == "adam":
            self.optimizer.state.clear()
        self._checkpoint("restore_best")
        return self.model

    def result(self, **extra):
        """Return independent histories and a summary; the model is trainer.model."""
        epochs = [r for r in self.history if r["event"] == "epoch"]
        latest = self.history[-1]
        continuation = self._continuation_controller.result() if self._continuation_controller is not None else None
        summary = {"optimizer": self.optimizer_name, "epoch": self.epoch,
                   "segment": self.segment, "p": self.p, "ci": latest["ci"],
                   "loss": -latest["ci"],
                   "best_ci": self._best_ci, "best_loss": -self._best_ci,
                   "p_gradient": latest["p_gradient"], "num_parameters": self.num_parameters,
                   "dCI_dp": latest["p_gradient"]["dCI_dp"] if latest["p_gradient"] else None,
                   "dloss_dp": latest["p_gradient"]["dloss_dp"] if latest["p_gradient"] else None,
                   "population_statistics": latest["population"]["statistics"] if latest["population"] else None,
                   "objective_evaluations": self.evaluation_count,
                   "continuation": continuation["summary"] if continuation else None,
                   "elapsed_seconds": time.perf_counter() - self._started,
                   "system": {"m": self.m, "n": self.n, "dR": self.dR, "dA": self.dA,
                              "dB": self.Kraus.shape[1], "nh": self.nh, "nv": self.nv, "encoding": self.encoding,
                              "seed": self.seed, "p_bounds": self.p_bounds,
                              "kraus_generator": getattr(self.kraus_generator, "__name__", repr(self.kraus_generator))},
                   **extra}
        return deepcopy({"summary": summary, "history": self.history,
                         "evaluations": self.evaluations, "events": self.events,
                         "loss_history": np.asarray([r["loss"] for r in epochs]),
                         "ci_history": np.asarray([r["ci"] for r in epochs]),
                         "best_ci_history": np.asarray([r["best_ci"] for r in epochs]),
                         "p_history": np.asarray([r["p"] for r in epochs]),
                         "continuation": continuation,
                         "continuation_history": self.continuation_history,
                         "dCI_dp_history": np.asarray([
                             r["p_gradient"]["dCI_dp"] if r["p_gradient"] and
                             r["p_gradient"]["dCI_dp"] is not None else np.nan for r in epochs]),
                         "best_parameters": self._best_parameters,
                         "current_parameters": self.pack_parameters(),
                         "parameter_info": self.parameter_info,
                         "hyperparams": self.hyperparams})


class _LiveMonitor:
    """One plot display plus tqdm widgets, or one HTML fallback without widgets."""

    def __init__(self, trainer, total, *, progress, plot, config=None):
        self.trainer, self.total, self.done = trainer, total, 0
        self.bar = self.handle = self.figure = None
        self.progress, self.plot = progress, plot
        swarm = trainer.optimizer_name != "adam"
        self.options = dict(convergence=True, samples=swarm, objective=False,
                            scatter=False, density=False, gradient=not swarm,
                            per_channel=False, personal_best=False, reference_ci=None,
                            p=False, p_gradient=False, continuation=False)
        supplied = dict(config or {})
        unknown = supplied.keys() - self.options.keys()
        if unknown:
            raise ValueError(f"Unknown plot_config keys: {sorted(unknown)}")
        self.options.update(supplied)
        for key, value in self.options.items():
            if key != "reference_ci" and not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"plot_config[{key!r}] must be a boolean.")
        reference = self.options["reference_ci"]
        if reference is not None and not math.isfinite(float(reference)):
            raise ValueError("reference_ci must be a finite total CI or None.")
        self.scale = trainer.n if self.options["per_channel"] else 1.
        self.ci_label = "CI / n (bits per channel use)" if self.options["per_channel"] else "CI (bits)"
        names = [name for name in ("convergence", "samples", "objective", "scatter", "density", "gradient",
                                  "p", "p_gradient", "continuation")
                 if self.options[name] and (swarm or name not in {"samples", "scatter", "density"})
                 and (name != "gradient" or not swarm)]
        if plot and not names:
            raise ValueError("Enable at least one applicable panel in plot_config.")
        self.panels = {}
        self.axes = ()
        self.notebook = False
        try:
            from IPython import get_ipython
            shell = get_ipython()
            self.notebook = shell is not None and getattr(shell, "kernel", None) is not None
        except ImportError:
            pass
        if progress:
            if self.notebook:
                try:
                    from tqdm.notebook import tqdm, IProgress
                    if IProgress is not None:
                        self.bar = tqdm(total=total, desc=trainer.optimizer_name, leave=False)
                except ImportError:
                    pass
            else:
                from tqdm.auto import tqdm
                self.bar = tqdm(total=total, desc=trainer.optimizer_name, dynamic_ncols=True, leave=False)
        if plot:
            import matplotlib.pyplot as plt
            count = len(names)
            if count <= 2:
                ratios = (3, 1.2) if names == ["convergence", "samples"] else (1,) * count
                self.figure, axes = plt.subplots(1, count, figsize=(12 if count == 2 else 9, 4),
                                                squeeze=False, gridspec_kw={"width_ratios": ratios})
                self.axes = tuple(axes.ravel())
            else:
                rows = math.ceil(count / 2)
                self.figure = plt.figure(figsize=(12, 3.5 * rows))
                layout = self.figure.add_gridspec(rows, 2)
                if count % 2:
                    self.axes = (self.figure.add_subplot(layout[0, :]),) + tuple(
                        self.figure.add_subplot(layout[1 + i // 2, i % 2]) for i in range(count - 1))
                else:
                    self.axes = tuple(self.figure.add_subplot(layout[i // 2, i % 2]) for i in range(count))
            self.panels = dict(zip(names, self.axes))
            if self.notebook:
                plt.close(self.figure)  # prevent a second automatic inline output
        if self.notebook and (plot or progress and self.bar is None):
            from IPython.display import display, HTML
            self.handle = display(HTML("Preparing training monitor…"), display_id=True)
        self.update(0, trainer.history[-1], draw=True)

    def update(self, done, record, *, draw):
        self.done = done
        if self.bar is not None:
            self.bar.update(done - self.bar.n)
            self.bar.set_postfix(CI=f'{record["ci"]:.6g}', best=f'{record["best_ci"]:.6g}',
                                 p=f'{record["p"]:.6g}', refresh=False)
        if not draw:
            return
        if self.figure is not None:
            self._draw()
        if self.handle is not None:
            self._display(record)
        elif self.figure is not None:
            self.figure.canvas.draw_idle()
            self.figure.canvas.flush_events()

    def _draw(self):
        for name, ax in self.panels.items():
            if name == "convergence":
                if self.trainer.optimizer_name == "adam":
                    self._draw_objective(ax)
                else:
                    self._draw_trajectories(ax)
            elif name == "samples":
                self._draw_samples(ax, self.trainer.history[-1])
            elif name == "objective":
                self._draw_objective(ax)
            elif name == "scatter":
                self._draw_swarm_convergence(ax, self.trainer.history)
            elif name == "density":
                self._draw_swarm_density(ax, self.trainer.history[-1])
            elif name == "gradient":
                self._draw_gradient(ax)
            elif name == "p":
                self._draw_p(ax)
            elif name == "p_gradient":
                self._draw_p_gradient(ax)
            elif name == "continuation":
                self._draw_continuation(ax)
        self.figure.tight_layout()

    def _reference(self, ax, *, horizontal=True):
        value = self.options["reference_ci"]
        if value is not None:
            method = ax.axhline if horizontal else ax.axvline
            method(float(value) / self.scale, color="#b33e3e", linestyle="--", linewidth=1,
                   label="Reference CI")

    def _draw_objective(self, ax):
        history = self.trainer.history
        ax.clear()
        x, current, best, segment = [], [], [], None
        for row in history:
            if segment is not None and row["segment"] != segment:
                x.append(np.nan)
                current.append(np.nan)
                best.append(np.nan)
            x.append(row["epoch"])
            current.append(row["ci"] / self.scale)
            best.append(row["best_ci"] / self.scale)
            segment = row["segment"]
        ax.plot(x, current, alpha=.65, label="Current CI")
        ax.plot(x, best, linestyle="--", label="Best within each p segment")
        self._reference(ax)
        ax.set(xlabel="Training step", ylabel=self.ci_label,
               title=f"Current and best CI, p={self.trainer.p:.6g}")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)

    def _draw_trajectories(self, ax):
        from matplotlib.ticker import MaxNLocator
        ax.clear()
        curves = {}
        history = self.trainer.history
        for index, row in enumerate(history):
            population = row.get("population")
            if population is None or row["event"] == "restore_best":
                continue
            values = population["ci"]
            if self.options["personal_best"] and population["kind"] == "particles":
                values = population["personal_best_ci"]
            identities = population.get("member_ids")
            if identities is None:
                # Old PSO histories have a stable particle order. Old Bees
                # histories have no lineage metadata; keep them as isolated dots.
                identities = [f"particle_{i}" if population["kind"] == "particles"
                              else f"legacy_{index}_{i}" for i in range(len(values))]
            for identity, value in zip(identities, values):
                curve = curves.setdefault((row["segment"], identity), ([], []))
                curve[0].append(row["epoch"])
                curve[1].append(float(value) / self.scale)
        label = "Particle CI" if self.trainer.optimizer_name == "pso" else "Retained-site CI"
        if self.trainer.optimizer_name == "pso" and self.options["personal_best"]:
            label = "Particle personal-best CI"
        for index, ((segment, identity), (xs, ys)) in enumerate(curves.items()):
            line, = ax.plot(xs, ys, color="#2878b5", alpha=.3, linewidth=.75,
                            marker=".", markersize=2, label=label if index == 0 else "_nolegend_")
            line.set_gid(f"member_trajectory:{segment}:{identity}")
        xs, best, segment = [], [], None
        for row in history:
            if segment is not None and row["segment"] != segment:
                xs.append(np.nan)
                best.append(np.nan)
                ax.axvline(row["epoch"], color="gray", linestyle=":", linewidth=.8, alpha=.5)
            xs.append(row["epoch"])
            best.append(row["best_ci"] / self.scale)
            segment = row["segment"]
        line, = ax.plot(xs, best, color="#202020", linewidth=2, label="Best at this p")
        line.set_gid("best_ci_trajectory")
        latest = history[-1]
        marker = ax.scatter([latest["epoch"]], [latest["best_ci"] / self.scale], marker="*", s=110,
                            color="#ffc533", edgecolors="#654600", linewidths=.7, zorder=5)
        marker.set_gid("best_ci_endpoint")
        self._reference(ax)
        ax.set(xlabel="Training step", ylabel=self.ci_label,
               title=f"{self.trainer.optimizer_name.upper()} convergence, p={self.trainer.p:.6g}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.15)
        ax.legend(fontsize=8)

    def _draw_samples(self, ax, record):
        from matplotlib.ticker import MaxNLocator
        ax.clear()
        values, label = self._member_scores(record)
        values = np.sort(values / self.scale)
        if not values.size:
            ax.text(.5, .5, "Awaiting swarm rescore", ha="center", transform=ax.transAxes)
            ax.set(xlabel="Sample rank", ylabel=self.ci_label, title="Latest samples")
            return
        ranks = np.arange(1, len(values) + 1)
        dots = ax.scatter(ranks, values, s=13, color="#2878b5", alpha=.65, linewidths=0,
                          label=f"{label}: {len(values)}")
        dots.set_gid("final_ci_samples")
        best = record["best_ci"] / self.scale
        ax.axhline(best, color="#202020", linewidth=1, linestyle="--", label="Best at this p")
        marker = ax.scatter([len(values)], [best], marker="*", s=120, color="#ffc533",
                            edgecolors="#654600", linewidths=.7, zorder=5)
        marker.set_gid("final_ci_best")
        ax.axhline(float(values.mean()), color="gray", linewidth=.8, linestyle=":")
        self._reference(ax)
        ax.text(.98, .04, f"max  {values.max():.6g}\nmean {values.mean():.6g}\nmin   {values.min():.6g}",
                ha="right", va="bottom", transform=ax.transAxes, fontsize=8,
                bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
        ax.set(xlabel="Sample rank (sorted)", ylabel=self.ci_label, title="Latest samples")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.15)
        ax.legend(fontsize=7, loc="upper left")

    def _draw_gradient(self, ax):
        ax.clear()
        rows = [r for r in self.trainer.history if r["gradient"] is not None]
        ax.plot([r["epoch"] for r in rows], [r["gradient"]["norm"] for r in rows],
                label="Weight gradient norm")
        ax.set(xlabel="Epoch", ylabel="Gradient norm", title="Adam has no population")
        ax.legend(fontsize=8)

    def _draw_p(self, ax):
        ax.clear()
        rows = self.trainer.history
        ax.plot([r["epoch"] for r in rows], [r["p"] for r in rows], color="#8a4b9e", linewidth=1.5)
        ax.set(xlabel="Training step", ylabel="p", title="Channel parameter continuation")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(alpha=.2)

    def _draw_p_gradient(self, ax):
        ax.clear()
        xs, ys = [], []
        for row in self.trainer.history:
            grad = row.get("p_gradient")
            if grad and grad.get("status") == "ok" and grad.get("dCI_dp") is not None:
                xs.append(row["epoch"])
                ys.append(grad["dCI_dp"] / self.scale)
        if not xs:
            for decision in getattr(self.trainer, "continuation_history", []):
                grad = decision.get("p_gradient")
                if grad and grad.get("status") == "ok":
                    xs.append(decision["epoch"])
                    ys.append(grad["dCI_dp"] / self.scale)
        ax.plot(xs, ys, marker=".", color="#34966c", linewidth=1)
        ax.set(xlabel="Training step", ylabel="d(CI/n)/dp" if self.scale != 1 else "dCI/dp",
               title="Sensitivity at fixed weights")
        ax.grid(alpha=.2)

    def _draw_continuation(self, ax):
        ax.clear()
        rows = getattr(self.trainer, "continuation_history", [])
        gains = [r for r in rows if r.get("window_gain") is not None]
        updates = [r for r in rows if r["status"] == "updated"]
        ax.plot([r["epoch"] for r in gains], [r["window_gain"] / self.scale for r in gains],
                color="#2878b5", linewidth=.9, alpha=.7, label="Same-p window gain")
        ax.plot([r["epoch"] for r in updates], [r["allowed_ci_drop"] / self.scale for r in updates],
                marker="o", markersize=4, linestyle="none", color="#8a4b9e", label="Allowed CI drop")
        ax.plot([r["epoch"] for r in updates], [r["actual_ci_drop"] / self.scale for r in updates],
                marker="x", markersize=5, linestyle="none", color="#d86e22", label="Measured CI drop")
        ax.set(xlabel="Training step", ylabel=self.ci_label, title="Continuation gains and drop checks")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)

    @staticmethod
    def _member_scores(record):
        population = record.get("population")
        if population is None:
            return np.empty(0), "Swarm"
        candidates = np.asarray(record.get("candidate_ci", []), dtype=float)
        if population["kind"] == "selected_sites" and candidates.size:
            return candidates, "Evaluated bees"
        label = "Selected bee sites" if population["kind"] == "selected_sites" else "Particles"
        return np.asarray(population["ci"], dtype=float), label

    @staticmethod
    def _offsets(size):
        # Cosmetic offsets only: never change CI values or consume training RNG.
        return (np.arange(size) * .6180339887498949) % 1. - .5

    def _draw_swarm_convergence(self, ax, history):
        from matplotlib.ticker import MaxNLocator
        ax.clear()
        xs, ys, site_x, site_y = [], [], [], []
        best_x, best_y, segment = [], [], None
        for row in history:
            if row.get("population") is None or row["event"] == "restore_best":
                continue
            values, _ = self._member_scores(row)
            values = values / self.scale
            xs.extend(row["epoch"] + .22 * self._offsets(values.size))
            ys.extend(values)
            if row["population"]["kind"] == "selected_sites":
                sites = np.asarray(row["population"]["ci"]) / self.scale
                site_x.extend(row["epoch"] + .22 * self._offsets(len(sites)))
                site_y.extend(sites)
            if segment is not None and row["segment"] != segment:
                best_x.append(np.nan)
                best_y.append(np.nan)
                ax.axvline(row["epoch"], color="gray", linestyle=":", linewidth=.8, alpha=.5)
            best_x.append(row["epoch"])
            best_y.append(row["best_ci"] / self.scale)
            segment = row["segment"]
        points = ax.scatter(xs, ys, s=9, alpha=.35, color="#2878b5", linewidths=0,
                            label="Each particle / evaluated bee")
        points.set_gid("swarm_ci_by_epoch")
        if site_y:
            sites = ax.scatter(site_x, site_y, s=15, marker="D", color="#d86e22", alpha=.8,
                               linewidths=0, label="Retained bee sites")
            sites.set_gid("bee_sites_by_epoch")
        line, = ax.plot(best_x, best_y, color="#b98000", marker="*", markersize=8,
                        linewidth=1.2, label="Best at each p")
        line.set_gid("swarm_best_by_epoch")
        self._reference(ax)
        ax.set(xlabel="Epoch (horizontal offsets separate dots)", ylabel=self.ci_label,
               title="Swarm convergence: one dot per member")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)

    def _draw_swarm_density(self, ax, record):
        ax.clear()
        values, label = self._member_scores(record)
        values = values / self.scale
        if not values.size:
            ax.text(.5, .5, "Swarm scores will refresh\nwhen training resumes.",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set(xlabel="CI (bits)", title="Latest swarm density")
            return
        best = record["best_ci"] / self.scale
        low, high = float(values.min()), float(values.max())
        spread = high - low
        tolerance = 64 * np.finfo(float).eps * max(1., abs(low), abs(high))
        if values.size > 1 and spread > tolerance:
            ax.hist(values, bins=min(30, max(5, math.ceil(math.sqrt(values.size)))), density=True,
                    color="#2878b5", alpha=.12)
            # A 1D Gaussian KDE using NumPy; no SciPy/widget dependency. A positive
            # bandwidth floor also handles a tight cluster with distant outliers.
            std = float(values.std(ddof=1))
            iqr = float(np.subtract(*np.percentile(values, [75, 25]))) / 1.34
            scale = min(std, iqr) if iqr > tolerance else std
            bandwidth = max(.9 * scale * values.size ** (-.2), spread / 100., tolerance)
            grid = np.linspace(low - 3 * bandwidth, high + 3 * bandwidth, 256)
            density = np.exp(-.5 * ((grid[:, None] - values[None, :]) / bandwidth) ** 2).mean(axis=1)
            density /= bandwidth * math.sqrt(2 * math.pi)
            line, = ax.plot(grid, density, color="#2878b5", linewidth=1.5, label="Smoothed CI density")
            line.set_gid("swarm_ci_density")
            low, high = min(low, float(grid[0])), max(high, float(grid[-1]))
            ax.set_ylabel("Probability density")
        else:
            ax.axvline(float(values.mean()), color="#2878b5", alpha=.5, label="Coincident CI values")
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.text(.03, .72, "Scores coincide to numerical precision",
                    transform=ax.transAxes, fontsize=8)
        # The strip uses display-height coordinates. Every x coordinate remains
        # the EXACT CI; vertical offsets only reveal overlapping members.
        points = ax.scatter(values, .13 + .13 * self._offsets(values.size),
                            transform=ax.get_xaxis_transform(), s=17, color="#2878b5",
                            alpha=.7, edgecolors="white", linewidths=.25, zorder=4,
                            label=f"{label}: {values.size}")
        points.set_gid("swarm_ci_members")
        population = record["population"]
        if population["kind"] == "selected_sites" and record["candidate_ci"].size:
            sites = np.asarray(population["ci"]) / self.scale
            selected = ax.scatter(sites, .30 + .08 * self._offsets(len(sites)),
                                  transform=ax.get_xaxis_transform(), marker="D", s=28,
                                  color="#d86e22", edgecolors="white", linewidths=.4, zorder=5,
                                  label=f"Retained sites: {len(sites)}")
            selected.set_gid("bee_ci_sites")
        ax.axvline(best, color="#b98000", linestyle="--", linewidth=1.2)
        marker = ax.scatter([best], [.43], transform=ax.get_xaxis_transform(), marker="*",
                            s=190, color="#ffc533", edgecolors="#654600", linewidths=.8,
                            zorder=6, label=f"Best at this p: {best:.6g}")
        marker.set_gid("swarm_ci_best")
        low, high = min(low, best), max(high, best)
        padding = max(.05 * (high - low), 1e-8 * max(1., abs(low), abs(high)))
        ax.set_xlim(low - padding, high + padding)
        self._reference(ax, horizontal=False)
        ax.set(xlabel=f"{self.ci_label}; dot height only separates members",
               title=f"Latest swarm density, p={record['p']:.6g}")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(axis="x", alpha=.15)

    def _display(self, record):
        import base64
        from io import BytesIO
        from IPython.display import HTML
        percent = 100. * self.done / self.total if self.total else 100.
        html = (f'<div><b>{self.trainer.optimizer_name}</b>: {self.done}/{self.total} epochs '
                f'({percent:.0f}%) · p={record["p"]:.7g} · CI={record["ci"]:.8g} '
                f'· best={record["best_ci"]:.8g}</div>')
        if self.progress and self.bar is None:
            html += f'<progress value="{self.done}" max="{max(self.total, 1)}" style="width:100%"></progress>'
        if self.figure is not None:
            buffer = BytesIO()
            self.figure.savefig(buffer, format="png", dpi=100)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
            html += f'<img alt="CI training monitor" src="data:image/png;base64,{encoded}" style="max-width:100%"/>'
        self.handle.update(HTML(html))

    def close(self, record):
        self.update(self.done, record, draw=True)
        if self.bar is not None:
            self.bar.close()
