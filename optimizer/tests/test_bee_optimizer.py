"""Bee library delegation, model integration, history, and objective refresh."""

from copy import deepcopy
import importlib.util
import unittest
from unittest.mock import patch

from bees_algorithm import BeesAlgorithm
import numpy as np
import torch

from optimizer import BeeOptimizer, generateOptimizer


class ToyModel:
    """A small FF model with registered parameters and an absolute Torch setter."""

    def __init__(self, value=0.3, target=0.8, width=1, device='cpu'):
        self.model = torch.nn.Linear(
            width, 1, bias=width > 1, dtype=torch.float64, device=device
        )
        self.params = list(self.model.parameters())
        self.parameterNames = [
            name for name, _ in self.model.named_parameters()
        ]
        self.problemConfig = {'p': target}
        with torch.no_grad():
            for parameter in self.params:
                parameter.fill_(value)

    def getParams(self):
        return self.params

    @torch.no_grad()
    def setParams(self, position):
        offset = 0
        for parameter in self.params:
            count = parameter.numel()
            parameter.copy_(
                position[offset : offset + count].reshape_as(parameter)
            )
            offset += count

    def getState(self):
        parameter = self.params[0]
        return self.model(
            torch.ones(
                parameter.shape[-1],
                dtype=parameter.dtype,
                device=parameter.device,
            )
        ).squeeze()


def objective(model):
    return -(model.getState() - model.problemConfig['p']).square()


class BeeTests(unittest.TestCase):
    """Test the wrapper contract; native search mechanics belong to the library."""

    def make(self, model=None, function=objective, **settings):
        """Construct a small, reproducible integration fixture."""
        config = dict(
            optimizerType='Bee',
            n_sites=3,
            n_elite_sites=1,
            n_foragers_site=2,
            n_foragers_elite=4,
            n_scouts=2,
            seed=7,
        )
        config.update(settings)
        return generateOptimizer(
            model or ToyModel(), config, objective=function
        )

    def assert_record_equal(self, left, right):
        """Compare scalar/tensor/nested history without NumPy conversions."""
        self.assertEqual(left.keys(), right.keys())
        for name in left:
            if isinstance(left[name], torch.Tensor):
                torch.testing.assert_close(
                    left[name], right[name], rtol=0, atol=0
                )
            elif isinstance(left[name], dict):
                self.assert_record_equal(left[name], right[name])
            else:
                self.assertEqual(left[name], right[name], name)

    def test_construction_and_zero_epochs_do_not_evaluate_or_mutate_model(self):
        model, calls = ToyModel(), []
        initial = model.params[0].detach().clone()
        optimizer = self.make(model, lambda m: calls.append(m))
        self.assertIsInstance(optimizer, BeeOptimizer)
        self.assertIsNone(optimizer.bees)
        self.assertIsNone(optimizer.positions)
        self.assertIsNone(optimizer.siteValues)
        self.assertEqual(optimizer.siteIds.tolist(), [0, 1, 2])
        self.assertEqual(optimizer.train(0, showProgress=False), [])
        self.assertEqual(calls, [])
        torch.testing.assert_close(model.params[0], initial)

    def test_invalid_objective_scores_do_not_publish_native_state(self):
        for value in (True, torch.ones(1), torch.tensor(1j), float('inf')):
            optimizer = self.make(function=lambda model: value)
            with (
                self.subTest(value=value),
                self.assertRaises((TypeError, FloatingPointError)),
            ):
                optimizer.step()
            self.assertIsNone(optimizer.bees)
            self.assertEqual(optimizer.history, [])
            self.assertEqual(optimizer.totalEvaluations, 0)

    def test_invalid_native_settings_and_wrapper_options_fail_before_scoring(
        self,
    ):
        cases = [
            dict(n_sites=0),
            dict(n_sites=True),
            dict(n_sites=3.0),
            dict(n_elite_sites=4),
            dict(n_foragers_site=0),
            dict(shrink_factor=1.1),
            dict(shrink_factor=True),
            dict(initial_ngh=-0.1),
            dict(min_param_value=1, max_param_value=1),
            dict(init_spread=-1),
            dict(init_spread='1'),
            dict(seed=-1),
            dict(seed=2**64),
            dict(seed=False),
            dict(hyperparams={}),
        ]
        for config in cases:
            with (
                self.subTest(config=config),
                self.assertRaises((TypeError, ValueError)),
            ):
                self.make(**config)

    def test_native_step_matches_direct_library_with_identical_initialization(
        self,
    ):
        """Compare real native states, including its selection and shrinking."""
        optimizer = self.make()
        optimizer.refreshObjective()
        reference_model = ToyModel()
        first_batch = True

        @torch.no_grad()
        def score(positions):
            """Score a native batch with the same supplied-model inclusion."""
            nonlocal first_batch
            if first_batch:
                positions[0] = optimizer._initial
                first_batch = False
            values = []
            for position in torch.as_tensor(positions, dtype=torch.float64):
                reference_model.setParams(position)
                values.append(float(objective(reference_model)))
            return values

        reference = BeesAlgorithm(
            score,
            optimizer._space,
            optimizer._native_parameters,
            vectorized=True,
            seed=optimizer.seed,
        )
        self.assertIs(type(optimizer.bees).step, BeesAlgorithm.step)
        with patch.object(
            optimizer.bees, 'step', wraps=optimizer.bees.step
        ) as native_step:
            optimizer.step()
        native_step.assert_called_once_with()
        reference.step()
        for actual, expected in zip(optimizer.bees._sites, reference._sites):
            np.testing.assert_array_equal(actual.position, expected.position)
            np.testing.assert_array_equal(actual.ngh, expected.ngh)
            self.assertEqual(
                (actual.score, actual.ttl), (expected.score, expected.ttl)
            )
        self.assertEqual(optimizer.bestValue, reference.best.score)

    def test_initial_population_and_counts_follow_native_budget(self):
        calls = []
        optimizer = self.make(
            function=lambda m: (calls.append(1), objective(m))[1]
        )
        optimizer.train(3, showProgress=False)
        budget = optimizer.bees.parameters.evaluations_per_iteration
        self.assertEqual(
            optimizer.initialState['objective_evaluations'], budget
        )
        self.assertEqual(len(calls), budget * 4)
        self.assertEqual(optimizer.totalEvaluations, len(calls))
        self.assertEqual(
            [r['objective_evaluations'] for r in optimizer.history],
            [budget] * 3,
        )
        self.assertEqual(optimizer.initialState['site_ids'].tolist(), [0, 1, 2])
        self.assertIn(
            -1, optimizer.initialState['evaluations']['site_ids'].tolist()
        )

    def test_initial_spread_and_supplied_model_are_adapted_without_local_search(
        self,
    ):
        model = ToyModel(value=0.95, target=0.95)
        optimizer = self.make(
            model, init_spread=0.02, min_param_value=0.8, max_param_value=1
        )
        optimizer.step()
        initial = optimizer.initialState['evaluations']['positions']
        self.assertTrue(((initial >= 0.93) & (initial <= 0.97)).all())
        self.assertEqual(float(initial[0, 0]), 0.95)
        self.assertEqual(optimizer.initialState['best_objective'], 0)
        self.assertEqual(optimizer.bestValue, 0)

    def test_native_seed_is_reproducible_and_does_not_consume_global_rngs(self):
        first_model, second_model = ToyModel(), ToyModel()
        torch_state = torch.get_rng_state().clone()
        numpy_state = np.random.get_state()
        first, second = self.make(first_model), self.make(second_model)
        first.train(3, showProgress=False)
        second.train(3, showProgress=False)
        torch.testing.assert_close(torch.get_rng_state(), torch_state)
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        self.assertEqual(
            first.bees._sampler.rng.bit_generator.state,
            second.bees._sampler.rng.bit_generator.state,
        )
        for left, right in zip(
            [first.initialState, *first.history],
            [second.initialState, *second.history],
        ):
            self.assert_record_equal(left, right)

    def test_history_scores_weights_biases_and_copies_are_consistent(self):
        optimizer = self.make(ToyModel(width=2))
        row = optimizer.step()
        saved = deepcopy(row)
        candidates = row['evaluations']['positions']
        torch.testing.assert_close(
            row['evaluations']['objectives'],
            -(candidates.sum(dim=1) - 0.8).square(),
        )
        self.assertEqual(
            [
                (p['name'], p['start'], p['stop'])
                for p in optimizer.parameterInfo
            ],
            [('weight', 0, 2), ('bias', 2, 3)],
        )
        optimizer.train(2, showProgress=False)
        self.assert_record_equal(row, saved)
        for value in row['evaluations'].values():
            if isinstance(value, torch.Tensor):
                self.assertEqual(value.device.type, 'cpu')
                self.assertIsNone(value.grad_fn)

    def test_native_restarts_preserve_parent_ids_and_retired_history(self):
        optimizer = self.make(
            function=lambda m: 1.0,
            n_sites=1,
            n_elite_sites=0,
            n_scouts=0,
            n_foragers_site=2,
            stagnation_limit=2,
        )
        optimizer.train(4, showProgress=False)
        self.assertEqual(
            [row['site_ids'].item() for row in optimizer.history], [0, 0, 1, 1]
        )
        row = optimizer.history[2]
        self.assertEqual(row['restarted_site_ids'].tolist(), [0])
        self.assertEqual(row['evaluations']['kinds'], ('restart', 'restart'))
        self.assertEqual(row['evaluations']['site_ids'].tolist(), [1, 1])
        self.assertEqual(row['evaluations']['parent_site_ids'].tolist(), [0, 0])

    def test_failed_first_step_can_retry_identically_to_clean_run(self):
        calls = 0

        def failing(model):
            """Fail after native initialization and one local evaluation."""
            nonlocal calls
            calls += 1
            if calls == 12:
                raise RuntimeError('candidate failed')
            return objective(model)

        optimizer = self.make(function=failing)
        with self.assertRaisesRegex(RuntimeError, 'candidate failed'):
            optimizer.step()
        self.assertIsNone(optimizer.bees)
        self.assertEqual((optimizer.epoch, optimizer.totalEvaluations), (0, 0))
        self.assertEqual(optimizer.history, [])
        self.assertAlmostEqual(float(optimizer.model.getState()), 0.3)
        optimizer.objective = objective
        optimizer.step()
        clean = self.make()
        clean.step()
        self.assert_record_equal(optimizer.initialState, clean.initialState)
        self.assert_record_equal(optimizer.history[0], clean.history[0])

    def test_later_evaluation_or_record_failure_restores_native_state(self):
        optimizer = self.make()
        optimizer.step()
        old = deepcopy(optimizer.history[-1])
        rng = deepcopy(optimizer.bees._sampler.rng.bit_generator.state)
        old_sites = optimizer.bees._sites
        optimizer.objective = lambda m: float('nan')
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        optimizer.objective = objective
        with patch.object(
            optimizer, '_make_record', side_effect=RuntimeError('record failed')
        ):
            with self.assertRaisesRegex(RuntimeError, 'record failed'):
                optimizer.step()
        self.assertIs(optimizer.bees._sites, old_sites)
        self.assertEqual(optimizer.bees._sampler.rng.bit_generator.state, rng)
        self.assert_record_equal(optimizer.history[-1], old)
        self.assertEqual(optimizer.epoch, 1)

    def test_refresh_updates_native_memories_without_search_or_geometry_changes(
        self,
    ):
        optimizer = self.make()
        optimizer.train(2, showProgress=False)
        old_positions, old_ids = optimizer.positions, optimizer.siteIds.tolist()
        old_geometry = dict(
            zip(
                old_ids,
                zip(
                    optimizer.neighborhoodRadii.tolist(),
                    optimizer.stagnationCounts.tolist(),
                ),
            )
        )
        rng = deepcopy(optimizer.bees._sampler.rng.bit_generator.state)
        old_records = deepcopy(optimizer.history)
        optimizer.model.problemConfig['p'] = -0.73
        with patch.object(
            optimizer.bees, 'step', side_effect=AssertionError('No search.')
        ):
            optimizer.refreshObjective()
        self.assertAlmostEqual(
            optimizer.bestValue, float(objective(optimizer.bestModel))
        )
        self.assertEqual(optimizer.currentP, -0.73)
        self.assertEqual(optimizer.bees._sampler.rng.bit_generator.state, rng)
        for site_id, position, radius, failures in zip(
            optimizer.siteIds.tolist(),
            optimizer.positions,
            optimizer.neighborhoodRadii.tolist(),
            optimizer.stagnationCounts.tolist(),
        ):
            torch.testing.assert_close(
                position, old_positions[old_ids.index(site_id)]
            )
            self.assertEqual((radius, failures), old_geometry[site_id])
        for actual, expected in zip(optimizer.history, old_records):
            self.assert_record_equal(actual, expected)
        self.assertEqual(
            optimizer.refreshHistory[-1]['objective_evaluations'], 4
        )

    def test_preserves_parameter_references_flags_and_existing_gradients(self):
        model = ToyModel(width=2)
        refs = model.getParams()[:]
        for parameter in refs:
            parameter.grad = torch.full_like(parameter, 4.0)
        optimizer = self.make(model)
        optimizer.train(3, showProgress=False)
        optimizer.refreshObjective()
        self.assertTrue(all(a is b for a, b in zip(refs, model.getParams())))
        for parameter in refs:
            self.assertTrue(parameter.requires_grad)
            torch.testing.assert_close(
                parameter.grad, torch.full_like(parameter, 4.0)
            )

    def test_best_model_and_reconfiguration_are_independent(self):
        optimizer = self.make()
        optimizer.train(2, showProgress=False)
        saved = optimizer.getBestModel()
        saved.setParams(torch.zeros(1, dtype=torch.float64))
        self.assertAlmostEqual(
            float(objective(optimizer.bestModel)), optimizer.bestValue
        )
        replacement = optimizer.updateOptimConfig(
            dict(optimizerType='Bee', n_sites=2, seed=3)
        )
        self.assertIsNone(replacement.bees)
        self.assertEqual(replacement.history, [])
        self.assertEqual(replacement.epoch, 0)


@unittest.skipUnless(
    importlib.util.find_spec('qucumber'), 'QuCumber is not installed'
)
class BeeRBMTests(unittest.TestCase):
    def test_actual_rbm_ci_all_weights_biases_and_changed_channel(self):
        from models.nn_state import Model
        from utils.algebra import applyChannel_toPure
        from utils.channels import getDepolKraus
        from utils.entropies import coherentInformation

        torch.manual_seed(21)
        model = Model(
            dict(
                m=1,
                n=3,
                encoding='d-ary',
                modelType='RBM',
                modelSpec={'nh': 12},
                p=0.063,
            )
        )
        target = torch.tensor(0.063, dtype=torch.float64, requires_grad=True)
        model.problemConfig['p'] = target
        refs = list(model.getParams())
        flags = [parameter.requires_grad for parameter in refs]

        def ci(m):
            return coherentInformation(
                applyChannel_toPure(
                    m.getState(), getDepolKraus(m.problemConfig['p']), 3
                )
            )

        initial = float(ci(model).detach())
        optimizer = generateOptimizer(
            model,
            dict(
                optimizerType='Bee',
                n_sites=3,
                n_elite_sites=1,
                n_foragers_site=4,
                n_foragers_elite=6,
                n_scouts=3,
                initial_ngh=0.01,
                init_spread=0.1,
                seed=7,
            ),
            objective=ci,
        )
        optimizer.train(4, showProgress=False)
        self.assertGreaterEqual(optimizer.bestValue, initial)
        self.assertAlmostEqual(
            optimizer.bestValue, float(ci(optimizer.getBestModel()).detach())
        )
        self.assertEqual(optimizer.history[-1]['positions'].shape, (3, 128))
        self.assertEqual(
            optimizer.history[-1]['evaluations']['positions'].shape, (17, 128)
        )
        names = [item['name'] for item in optimizer.parameterInfo]
        for network in ('rbm_am', 'rbm_ph'):
            for field in ('weights', 'visible_bias', 'hidden_bias'):
                self.assertIn(f'{network}.{field}', names)
        native = [
            parameter
            for name in model.model.networks
            for parameter in getattr(model.model, name).parameters()
        ]
        self.assertTrue(
            all(a is b is c for a, b, c in zip(refs, model.getParams(), native))
        )
        self.assertEqual(
            [parameter.requires_grad for parameter in model.getParams()], flags
        )
        self.assertTrue(
            all(parameter.grad is None for parameter in model.getParams())
        )
        self.assertIsNone(target.grad)
        self.assertTrue(
            torch.isfinite(torch.autograd.grad(ci(model), target)[0])
        )
        model.problemConfig['p'] = 0.0631
        optimizer.refreshObjective()
        self.assertAlmostEqual(
            optimizer.bestValue, float(ci(optimizer.bestModel).detach())
        )
        self.assertEqual(optimizer.refreshHistory[-1]['p'], 0.0631)
