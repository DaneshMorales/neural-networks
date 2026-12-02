"""Bees dynamics, candidate logging, reproducibility, objective changes, and RBM CI."""
from copy import deepcopy
from io import StringIO
import importlib.util
import unittest
from unittest.mock import patch

import torch

from optimizer import BeeOptimizer, generateOptimizer


class ToyModel:
    """A small FF model with registered parameters and an absolute Torch setter."""
    def __init__(self, value=0.3, target=0.8, width=1, device='cpu'):
        self.model = torch.nn.Linear(width, 1, bias=width > 1, dtype=torch.float64, device=device)
        self.params = list(self.model.parameters())
        self.parameterNames = [name for name, _ in self.model.named_parameters()]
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
            parameter.copy_(position[offset:offset + count].reshape_as(parameter))
            offset += count

    def getState(self):
        parameter = self.params[0]
        return self.model(torch.ones(parameter.shape[-1], dtype=parameter.dtype, device=parameter.device)).squeeze()


def objective(model):
    return -(model.getState() - model.problemConfig['p']).square()


class BeeTests(unittest.TestCase):
    def make(self, model=None, function=objective, **kwargs):
        config = dict(optimizerType='Bee', n_sites=3, n_elite_sites=1,
                      n_foragers_site=2, n_foragers_elite=4, n_scouts=2, seed=7)
        config.update(kwargs)
        return generateOptimizer(model or ToyModel(), config, objective=function)

    def assert_record_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for name in left:
            if isinstance(left[name], torch.Tensor):
                torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
            elif isinstance(left[name], dict):
                self.assert_record_equal(left[name], right[name])
            else:
                self.assertEqual(left[name], right[name], name)

    def test_constructor_defaults_no_objective_calls_and_population_copies(self):
        model, calls = ToyModel(), []
        initial = model.params[0].detach().clone()
        config = {'optimizerType': 'Bee', 'seed': 23}
        optimizer = generateOptimizer(model, config, objective=lambda m: calls.append(1))
        self.assertIsInstance(optimizer, BeeOptimizer)
        self.assertEqual(optimizer.positions.shape, (5, 1))
        self.assertEqual(optimizer.initialRadius, 10)
        self.assertEqual(optimizer.optimConfig['shrink_factor'], 0.2)
        self.assertEqual(calls, [])
        self.assertIsNone(optimizer.siteValues)
        self.assertIsNone(optimizer.bestValue)
        self.assertIsNone(optimizer.initialState)
        self.assertEqual(optimizer.totalEvaluations, 0)
        torch.testing.assert_close(optimizer.positions[0], initial.flatten())
        torch.testing.assert_close(model.params[0], initial)
        config['n_sites'] = 1
        optimizer.positions.fill_(0)
        optimizer.neighborhoodRadii.fill_(0)
        self.assertEqual(optimizer.optimConfig['n_sites'], 5)
        self.assertEqual(optimizer.positions[0].item(), 0.3)
        self.assertEqual(optimizer.neighborhoodRadii[0].item(), 10)

    def test_invalid_config_fields_types_and_ranges(self):
        cases = [({'n_sites': 0}, ValueError), ({'n_sites': True}, TypeError),
                 ({'n_sites': 3.0}, TypeError), ({'n_elite_sites': -1}, ValueError),
                 ({'n_elite_sites': 4, 'n_sites': 3}, ValueError),
                 ({'n_foragers_site': 0}, ValueError), ({'n_foragers_elite': False}, TypeError),
                 ({'n_scouts': -1}, ValueError), ({'stagnation_limit': -1}, ValueError),
                 ({'stagnation_limit': 1.0}, TypeError), ({'shrink_factor': 1.1}, ValueError),
                 ({'initial_ngh': -0.1}, ValueError), ({'initial_ngh': [0.1]}, TypeError),
                 ({'initial_ngh': torch.tensor(0.1)}, TypeError), ({'shrink_factor': True}, TypeError),
                 ({'shrink_factor': float('nan')}, ValueError),
                 ({'min_param_value': 1, 'max_param_value': 1}, ValueError),
                 ({'min_param_value': -1e308, 'max_param_value': 1e308}, ValueError),
                 ({'max_param_value': float('inf')}, ValueError),
                 ({'init_spread': -1}, ValueError), ({'init_spread': '1'}, TypeError),
                 ({'seed': -1}, ValueError), ({'seed': 2**64}, ValueError),
                 ({'seed': False}, TypeError), ({'seed': 1.0}, TypeError),
                 ({'hyperparams': {}}, ValueError), ({'lr': 0.1}, ValueError),
                 ({'backprop_through_updates': True}, ValueError)]
        for fields, error in cases:
            with self.subTest(fields=fields), self.assertRaises(error):
                generateOptimizer(ToyModel(), {'optimizerType': 'Bee', **fields}, objective=objective)
        with self.assertRaises(ValueError):
            BeeOptimizer(ToyModel(), {'optimizerType': 'PSO'})
        with self.assertRaises(TypeError):
            BeeOptimizer(ToyModel(), [])
        with self.assertRaises(TypeError):
            BeeOptimizer(ToyModel(), {'optimizerType': 'Bee', 1: 2})
        with self.assertRaises(TypeError):
            self.make(function=5)

    def test_model_protocol_parameter_and_dtype_bounds_validation(self):
        model = ToyModel()
        p = model.params[0]
        cases = [([], ValueError), ([p, p], ValueError), ([p.detach().to(torch.complex128)], TypeError),
                 ([torch.ones(1, dtype=torch.int64)], TypeError), ([p.clone()], TypeError),
                 ([torch.tensor(float('inf'))], ValueError), ([torch.empty(0)], ValueError),
                 ([p, torch.ones(1, dtype=torch.float32)], ValueError)]
        for parameters, error in cases:
            model = ToyModel()
            model.params = parameters
            with self.subTest(parameters=parameters), self.assertRaises(error):
                self.make(model)
        model = ToyModel()
        model.setParams = None
        with self.assertRaises(TypeError):
            self.make(model)
        model = ToyModel()
        model.parameterNames = []
        with self.assertRaises(ValueError):
            self.make(model)
        with self.assertRaises(ValueError):
            self.make(ToyModel(-0.3), min_param_value=0, max_param_value=1)
        for lower, upper in [(-1e100, 1e100), (0.3, 0.300000001)]:
            model = ToyModel()
            model.model.float()
            model.params = list(model.model.parameters())
            with self.assertRaises(ValueError):
                self.make(model, min_param_value=lower, max_param_value=upper)

    def test_initial_spread_is_separate_from_local_radius_and_global_bounds(self):
        optimizer = self.make(ToyModel(0.95), min_param_value=0.8, max_param_value=1,
                              init_spread=0.02, initial_ngh=0.5)
        self.assertTrue(((optimizer.positions >= 0.93) & (optimizer.positions <= 0.97)).all())
        self.assertAlmostEqual(optimizer.initialRadius, 0.05)
        optimizer.train(8, showProgress=False)
        for row in optimizer.history:
            candidates = row['evaluations']['positions']
            self.assertTrue(((candidates >= 0.8) & (candidates <= 1)).all())
        self.assertTrue(any((row['evaluations']['positions'] < 0.93).any() for row in optimizer.history))

    def test_private_rng_reproducibility_and_global_rng_preservation(self):
        first_model, second_model = ToyModel(), ToyModel()
        global_state = torch.get_rng_state().clone()
        a, b = self.make(first_model), self.make(second_model)
        a.train(6, showProgress=False)
        torch.rand(20)
        torch.set_rng_state(global_state)
        b.train(6, showProgress=False)
        torch.testing.assert_close(torch.get_rng_state(), global_state, rtol=0, atol=0)
        for left, right in zip(a.history, b.history):
            self.assert_record_equal(left, right)
        model = ToyModel()
        global_state = torch.get_rng_state().clone()
        random_seeded = generateOptimizer(model, {'optimizerType': 'Bee'})
        self.assertIsInstance(random_seeded.seed, int)
        torch.testing.assert_close(torch.get_rng_state(), global_state, rtol=0, atol=0)

    def test_elite_recruits_follow_initial_ci_ranking_not_site_creation_order(self):
        draws = torch.tensor([[0.1], [0.4], [0.9]], dtype=torch.float64)
        with patch.object(BeeOptimizer, '_random', return_value=draws):
            optimizer = self.make(min_param_value=-1, max_param_value=1)
        row = optimizer.step()
        initial = optimizer.initialState
        self.assertEqual(initial['site_ids'][0].item(), 2)
        self.assertEqual(initial['site_objectives'].tolist(), sorted(initial['site_objectives'].tolist(), reverse=True))
        parents = row['evaluations']['parent_site_ids']
        for rank, site_id in enumerate(initial['site_ids']):
            self.assertEqual(int((parents == site_id).sum()), 4 if rank == 0 else 2)
        self.assertEqual(row['evaluations']['kinds'], ('forager',) * 8 + ('scout',) * 2)
        self.assertEqual(int((parents == -1).sum()), 2)
        self.assertEqual(row['elite_mask'].tolist(), [True, False, False])
        self.assertEqual(row['objective_evaluations'], 10)
        self.assertEqual(row['total_evaluations'], 13)

    def test_local_trials_perturb_every_coordinate_with_radius_then_clip(self):
        optimizer = self.make(ToyModel(value=0.9, width=2), n_sites=1, n_elite_sites=0,
                              n_foragers_site=2, n_scouts=0, min_param_value=-1,
                              max_param_value=1, initial_ngh=0.4)
        draws = torch.tensor([[0.25, 0.5, 0.75], [0.9, 0.1, 0.75]], dtype=torch.float64)
        with patch.object(optimizer, '_random', return_value=draws):
            row = optimizer.step()
        expected = torch.tensor([[0.7, 0.9, 1.0], [1.0, 0.58, 1.0]], dtype=torch.float64)
        torch.testing.assert_close(row['evaluations']['positions'], expected)
        torch.testing.assert_close(row['evaluations']['objectives'], -(expected.sum(dim=1) - 0.8).square())

    def test_failed_local_search_shrinks_and_ties_preserve_incumbent(self):
        optimizer = self.make(function=lambda m: 1.0, init_spread=0, n_scouts=0, shrink_factor=0.25)
        positions = optimizer.positions.clone()
        optimizer.step()
        incumbent = optimizer.bestModel
        optimizer.step()
        torch.testing.assert_close(optimizer.positions, positions)
        torch.testing.assert_close(optimizer.neighborhoodRadii, torch.full((3,), 10 * 0.75**2, dtype=torch.float64))
        self.assertEqual(optimizer.stagnationCounts.tolist(), [2, 2, 2])
        self.assertEqual(optimizer.siteIds.tolist(), [0, 1, 2])
        self.assertIs(optimizer.bestModel, incumbent)

    def test_improvement_resets_failures_but_keeps_shrunken_radius(self):
        optimizer = self.make(n_sites=1, n_elite_sites=0, n_foragers_site=1, n_scouts=0,
                              min_param_value=-1, max_param_value=1, shrink_factor=0.2)
        with patch.object(optimizer, '_random', return_value=torch.tensor([[0.5]], dtype=torch.float64)):
            optimizer.step()
        self.assertEqual(optimizer.stagnationCounts.item(), 1)
        self.assertEqual(optimizer.neighborhoodRadii.item(), 0.8)
        with patch.object(optimizer, '_random', return_value=torch.tensor([[0.75]], dtype=torch.float64)):
            optimizer.step()
        self.assertAlmostEqual(optimizer.positions.item(), 0.7)
        self.assertEqual(optimizer.stagnationCounts.item(), 0)
        self.assertEqual(optimizer.neighborhoodRadii.item(), 0.8)
        self.assertEqual(optimizer.siteIds.item(), 0)

    def test_abandonment_reuses_budget_and_resets_radius_failures_and_identity(self):
        optimizer = self.make(function=lambda m: 1.0, n_sites=1, n_elite_sites=0,
                              n_foragers_site=2, n_scouts=0, stagnation_limit=2, shrink_factor=0.5)
        optimizer.train(2, showProgress=False)
        old_best = optimizer.bestModel
        self.assertEqual(optimizer.neighborhoodRadii.item(), 2.5)
        row = optimizer.step()
        self.assertEqual(row['restarted_site_ids'].tolist(), [0])
        self.assertEqual(row['site_ids'].tolist(), [1])
        self.assertEqual(row['neighborhood_radii'].tolist(), [10])
        self.assertEqual(row['stagnation_counts'].tolist(), [0])
        self.assertEqual(row['evaluations']['kinds'], ('restart', 'restart'))
        self.assertEqual(row['evaluations']['parent_site_ids'].tolist(), [0, 0])
        self.assertEqual(row['evaluations']['site_ids'].tolist(), [1, 1])
        self.assertEqual(optimizer.totalEvaluations, 7)
        self.assertIs(optimizer.bestModel, old_best)

    def test_zero_stagnation_can_lose_initial_site_without_losing_initial_incumbent(self):
        optimizer = self.make(ToyModel(target=0.3), n_sites=1, n_elite_sites=0,
                              n_foragers_site=2, n_scouts=0, stagnation_limit=0)
        row = optimizer.step()
        self.assertEqual(optimizer.bestValue, 0)
        self.assertEqual(row['objective_before'], 0)
        self.assertLess(row['objective'], 0)
        self.assertEqual(optimizer.bestModel.getState().item(), 0.3)
        self.assertEqual(optimizer.model.getState().item(), optimizer.positions.item())
        self.assertEqual(set(row['evaluations']['kinds']), {'restart'})
        self.assertEqual(row['best_site'], 0)

    def test_scout_replaces_site_and_receives_fresh_identity(self):
        optimizer = self.make(n_sites=1, n_elite_sites=0, n_foragers_site=1, n_scouts=1,
                              min_param_value=-1, max_param_value=1, initial_ngh=0)
        with patch.object(optimizer, '_random', side_effect=[torch.tensor([[0.5]], dtype=torch.float64),
                                                           torch.tensor([[0.9]], dtype=torch.float64)]):
            row = optimizer.step()
        self.assertEqual(row['site_ids'].tolist(), [1])
        self.assertEqual(row['evaluations']['site_ids'].tolist(), [0, 1])
        self.assertEqual(row['evaluations']['parent_site_ids'].tolist(), [0, -1])
        self.assertAlmostEqual(row['positions'].item(), 0.8)
        self.assertAlmostEqual(optimizer.bestValue, 0)

    def test_zero_and_full_shrink_factors_and_zero_radius(self):
        for shrink, expected in [(0, 10), (1, 0)]:
            optimizer = self.make(function=lambda m: 1.0, n_scouts=0, shrink_factor=shrink)
            optimizer.train(2, showProgress=False)
            self.assertEqual(optimizer.neighborhoodRadii.tolist(), [expected] * 3)
        optimizer = self.make(initial_ngh=0, init_spread=0, n_scouts=0)
        optimizer.train(2, showProgress=False)
        torch.testing.assert_close(optimizer.positions, torch.full((3, 1), 0.3, dtype=torch.float64))
        self.assertEqual(optimizer.stagnationCounts.tolist(), [2] * 3)

    def test_no_elite_and_all_elite_sites_have_valid_distinct_budgets(self):
        for elite, expected in [(0, 8), (3, 14)]:
            optimizer = self.make(n_elite_sites=elite)
            self.assertEqual(optimizer.step()['objective_evaluations'], expected)

    def test_known_quadratic_maximum_converges_and_best_history_is_monotone(self):
        optimizer = self.make(ToyModel(-0.8, target=0.733), n_sites=4, n_foragers_site=10,
                              n_foragers_elite=20, n_scouts=5, min_param_value=-1, max_param_value=1,
                              initial_ngh=0.5, stagnation_limit=15)
        optimizer.train(70, showProgress=False)
        self.assertGreater(optimizer.bestValue, -1e-9)
        self.assertAlmostEqual(optimizer.bestPosition.item(), 0.733, delta=4e-5)
        values = [row['best_objective'] for row in optimizer.history]
        self.assertEqual(values, sorted(values))

    def test_full_history_is_complete_detached_and_independent(self):
        optimizer = self.make(ToyModel(width=2))
        row = optimizer.step()
        saved, initial = deepcopy(row), deepcopy(optimizer.initialState)
        candidates = row['evaluations']['positions']
        torch.testing.assert_close(row['evaluations']['objectives'], -(candidates.sum(dim=1) - 0.8).square())
        torch.testing.assert_close(row['site_objectives'], -(row['positions'].sum(dim=1) - 0.8).square())
        torch.testing.assert_close(row['parameter_mean'], row['positions'].mean(dim=0))
        torch.testing.assert_close(row['parameter_variance'], row['positions'].var(dim=0, unbiased=False))
        self.assertEqual(row['loss'], -row['objective'])
        self.assertEqual(optimizer.parameterInfo, [dict(name='weight', shape=(1, 2), start=0, stop=2),
                                                   dict(name='bias', shape=(1,), start=2, stop=3)])
        def check_detached(data):
            for value in data.values():
                if isinstance(value, torch.Tensor):
                    self.assertEqual(value.device.type, 'cpu')
                    self.assertFalse(value.requires_grad)
                    self.assertIsNone(value.grad_fn)
                elif isinstance(value, dict):
                    check_detached(value)
        check_detached(row)
        optimizer.train(3, showProgress=False)
        self.assert_record_equal(row, saved)
        self.assert_record_equal(optimizer.initialState, initial)
        self.assertEqual([r['epoch'] for r in optimizer.history], [1, 2, 3, 4])
        torch.testing.assert_close(optimizer.siteValues, optimizer.history[-1]['site_objectives'])

    def test_counts_zero_epochs_repeated_training_and_refresh(self):
        calls = []
        optimizer = self.make(function=lambda m: (calls.append(1), objective(m))[1])
        history = optimizer.train(0, showProgress=False)
        self.assertEqual(history, [])
        self.assertEqual(calls, [])
        self.assertIs(history, optimizer.train(2, showProgress=False))
        self.assertEqual(len(calls), 23)
        optimizer.refreshObjective()
        self.assertEqual(len(calls), 27)
        optimizer.train(1, showProgress=False)
        self.assertEqual(len(calls), 37)
        self.assertEqual(optimizer.totalEvaluations, 37)
        records = [optimizer.initialState, *history, *optimizer.refreshHistory]
        self.assertEqual(sum(row['objective_evaluations'] for row in records), 37)

    def test_no_backward_or_parameter_gradient_mutation(self):
        target = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
        target.grad = torch.tensor(9.0, dtype=torch.float64)
        model = ToyModel(target=target)
        parameter = model.params[0]
        parameter.grad = torch.full_like(parameter, 4)
        parameter.register_hook(lambda g: self.fail('Bees must not call backward.'))
        def score(m):
            self.assertFalse(torch.is_grad_enabled())
            return objective(m)
        optimizer = self.make(model, function=score)
        optimizer.train(3, showProgress=False)
        optimizer.refreshObjective()
        self.assertIs(model.params[0], parameter)
        self.assertTrue(parameter.requires_grad)
        torch.testing.assert_close(parameter.grad, torch.full_like(parameter, 4))
        self.assertEqual(target.grad.item(), 9)

    def test_invalid_objectives_restore_weights_rng_and_unpublished_state(self):
        cases = [(lambda m: True, TypeError), (lambda m: complex(1), TypeError),
                 (lambda m: torch.ones(1), ValueError), (lambda m: torch.tensor(1), TypeError),
                 (lambda m: torch.tensor(1j), TypeError), (lambda m: float('nan'), FloatingPointError),
                 (lambda m: torch.tensor(float('inf')), FloatingPointError), (None, ValueError)]
        for function, error in cases:
            optimizer = self.make(function=function)
            positions, rng = optimizer.positions.clone(), optimizer._generator.get_state()
            with self.subTest(error=error), self.assertRaises(error):
                optimizer.step()
            torch.testing.assert_close(optimizer.positions, positions)
            torch.testing.assert_close(optimizer._generator.get_state(), rng)
            self.assertEqual(optimizer.model.getState().item(), 0.3)
            self.assertIsNone(optimizer.siteValues)
            self.assertIsNone(optimizer.bestValue)
            self.assertIsNone(optimizer.initialState)
            self.assertEqual((optimizer.epoch, optimizer.totalEvaluations, optimizer._nextSiteId), (0, 0, 3))
            self.assertEqual(optimizer.history, [])
        self.assertEqual(self.make(function=lambda m: 1).step()['objective'], 1)

    def test_mid_iteration_failure_restores_rng_and_retry_matches_clean_run(self):
        for limit in (10, 0):
            calls = 0
            def failing(m):
                nonlocal calls
                calls += 1
                if calls == 9:  # After initialization and some local/restart trials.
                    raise RuntimeError('candidate failed')
                return objective(m)
            optimizer = self.make(function=failing, stagnation_limit=limit)
            with self.subTest(stagnation_limit=limit), self.assertRaisesRegex(RuntimeError, 'candidate failed'):
                optimizer.step()
            self.assertIsNone(optimizer.initialState)
            self.assertEqual(optimizer._nextSiteId, 3)
            optimizer.objective = objective
            optimizer.step()
            clean = self.make(stagnation_limit=limit)
            clean.step()
            self.assert_record_equal(optimizer.history[0], clean.history[0])
            self.assert_record_equal(optimizer.initialState, clean.initialState)

    def test_later_objective_and_snapshot_failures_do_not_commit(self):
        optimizer = self.make()
        optimizer.step()
        saved = deepcopy(optimizer.history[-1])
        original, rng, best_model = optimizer._pack_parameters(), optimizer._generator.get_state(), optimizer.bestModel
        optimizer.objective = lambda m: float('nan')
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        optimizer.objective = objective
        with patch.object(optimizer, '_make_record', side_effect=RuntimeError('snapshot failed')):
            with self.assertRaisesRegex(RuntimeError, 'snapshot failed'):
                optimizer.step()
        self.assert_record_equal(optimizer.history[-1], saved)
        torch.testing.assert_close(optimizer._pack_parameters(), original)
        torch.testing.assert_close(optimizer._generator.get_state(), rng)
        self.assertIs(optimizer.bestModel, best_model)
        self.assertEqual((optimizer.epoch, len(optimizer.history), optimizer.totalEvaluations), (1, 1, 13))

    def test_refresh_rescores_reranks_preserving_each_sites_geometry_and_identity(self):
        optimizer = self.make()
        optimizer.train(3, showProgress=False)
        old_history, old_initial = deepcopy(optimizer.history), deepcopy(optimizer.initialState)
        old_sites = {site.id: site for site in optimizer._sites}
        incumbent, rng = optimizer.bestPosition.clone(), optimizer._generator.get_state()
        next_id, old_total = optimizer._nextSiteId, optimizer.totalEvaluations
        optimizer.model.problemConfig['p'] = -0.73
        expected = {i: -(site.position.item() + 0.73)**2 for i, site in old_sites.items()}
        expected_best = max(*expected.values(), -(incumbent.item() + 0.73)**2)
        self.assertIsNone(optimizer.refreshObjective())
        self.assertAlmostEqual(optimizer.bestValue, expected_best)
        self.assertAlmostEqual(optimizer.bestValue, float(objective(optimizer.bestModel)))
        self.assertEqual(optimizer.bestModel.problemConfig['p'], -0.73)
        self.assertEqual(optimizer.currentP, -0.73)
        self.assertAlmostEqual(optimizer.currentValue, max(expected.values()))
        for site in optimizer._sites:
            previous = old_sites[site.id]
            torch.testing.assert_close(site.position, previous.position)
            self.assertEqual((site.radius, site.failures), (previous.radius, previous.failures))
        self.assertEqual((optimizer.epoch, optimizer.objectiveVersion, optimizer._nextSiteId), (3, 1, next_id))
        self.assertEqual(optimizer.totalEvaluations, old_total + 4)
        torch.testing.assert_close(optimizer._generator.get_state(), rng)
        for left, right in zip(old_history, optimizer.history):
            self.assert_record_equal(left, right)
        self.assert_record_equal(old_initial, optimizer.initialState)
        refresh = optimizer.refreshHistory[0]
        self.assertEqual(refresh['evaluations']['kinds'], ('site',) * 3 + ('incumbent',))
        self.assertEqual((refresh['event'], refresh['objective_version']), ('refresh', 1))
        optimizer.step()
        self.assertEqual(optimizer.history[-1]['objective_version'], 1)

    def test_refresh_before_training_avoids_duplicate_initial_scoring(self):
        calls = []
        optimizer = self.make(function=lambda m: (calls.append(1), objective(m))[1])
        optimizer.refreshObjective()
        self.assertEqual((len(calls), optimizer.epoch), (4, 0))
        self.assertIsNone(optimizer.initialState)
        optimizer.step()
        self.assertEqual(len(calls), 14)
        self.assertEqual(optimizer.initialState['objective_evaluations'], 0)
        self.assertEqual(optimizer.initialState['evaluations']['positions'].shape, (0, 1))
        self.assertEqual(optimizer.initialState['objective_version'], 1)

    def test_refresh_failures_preserve_state_logs_and_restore_live_model(self):
        optimizer = self.make()
        optimizer.train(2, showProgress=False)
        old_sites, original = optimizer._sites, optimizer._pack_parameters()
        best_model, old_total = optimizer.bestModel, optimizer.totalEvaluations
        calls = 0
        def failing(m):
            nonlocal calls
            calls += 1
            return float('nan') if calls == 4 else objective(m)
        optimizer.model.problemConfig['p'] = -0.73
        optimizer.objective = failing
        with self.assertRaises(FloatingPointError):
            optimizer.refreshObjective()
        optimizer.objective = objective
        with patch.object(optimizer, '_snapshot_at', side_effect=RuntimeError('copy failed')):
            with self.assertRaisesRegex(RuntimeError, 'copy failed'):
                optimizer.refreshObjective()
        self.assertIs(optimizer._sites, old_sites)
        self.assertIs(optimizer.bestModel, best_model)
        torch.testing.assert_close(optimizer._pack_parameters(), original)
        self.assertEqual(optimizer.refreshHistory, [])
        self.assertEqual((optimizer.epoch, optimizer.objectiveVersion, optimizer.totalEvaluations), (2, 0, old_total))
        optimizer.refreshObjective()
        self.assertEqual(optimizer.objectiveVersion, 1)

    def test_continuation_precedes_graphing_and_p_snapshots_remain_paired(self):
        events = []
        class Continuation:
            def afterStep(self, optimizer):
                events.append(('continue', optimizer.epoch, optimizer.history[-1]['p']))
                optimizer.model.problemConfig['p'] = -0.2
                optimizer.refreshObjective()
        class Graph:
            def start(self, optimizer):
                events.append('start')
            def afterStep(self, optimizer):
                events.append(('graph', optimizer.epoch, optimizer.currentP))
            def finish(self, optimizer):
                events.append('finish')
        optimizer = self.make(ToyModel(target=torch.tensor(0.8, dtype=torch.float64, requires_grad=True)))
        optimizer.continuationPolicy, optimizer.graphingPolicy = Continuation(), Graph()
        optimizer.train(1, showProgress=False)
        self.assertEqual(events, ['start', ('continue', 1, 0.8), ('graph', 1, -0.2), 'finish'])
        self.assertEqual(optimizer.history[0]['objective_version'], 0)
        self.assertEqual(optimizer.refreshHistory[0]['p'], -0.2)
        optimizer.model.problemConfig['p'] = torch.tensor([0.1, 0.2], requires_grad=True)
        self.assertEqual(optimizer._p_snapshot(), tuple(optimizer.model.problemConfig['p'].detach().tolist()))

    def test_best_model_and_reconfiguration_are_independent(self):
        optimizer = self.make()
        optimizer.train(3, showProgress=False)
        saved = optimizer.getBestModel()
        before = optimizer.bestPosition.clone()
        self.assertIs(saved.getParams()[0], saved.model.weight)
        saved.setParams(before + 3)
        torch.testing.assert_close(optimizer.bestPosition, before)
        replacement = optimizer.updateOptimConfig({'optimizerType': 'Bee', 'n_sites': 2,
                                                    'seed': 3, 'init_spread': 0.1})
        self.assertIs(replacement.objective, optimizer.objective)
        self.assertEqual(replacement.epoch, 0)
        self.assertEqual(replacement.history, [])
        self.assertIsNone(replacement.siteValues)
        torch.testing.assert_close(replacement.positions[0], before)
        self.assertEqual(optimizer.epoch, 3)

    def test_external_parameter_replacement_reordering_and_shapes_are_rejected(self):
        for kind in ('replace', 'reorder', 'shape', 'dtype'):
            model = ToyModel(width=2)
            optimizer = self.make(model)
            if kind == 'replace':
                model.params = [parameter.detach().clone() for parameter in model.params]
            elif kind == 'reorder':
                model.params.reverse()
            elif kind == 'shape':
                model.params[0].data = model.params[0].data.reshape(-1)
            else:
                model.model.float()
            with self.subTest(kind=kind), self.assertRaises(RuntimeError):
                optimizer.step()
            self.assertEqual(optimizer.history, [])

    def test_real_tqdm_shows_cached_ci_and_cumulative_epochs_without_extra_calls(self):
        from tqdm import tqdm
        stream, bars, calls = StringIO(), [], []
        optimizer = self.make(function=lambda m: (calls.append(1), objective(m))[1])
        def bar_factory(*args, **kwargs):
            kwargs.update(file=stream, mininterval=0, miniters=1, dynamic_ncols=False, ncols=130)
            bar = tqdm(*args, **kwargs)
            bars.append(bar)
            return bar
        with patch('tqdm.auto.tqdm', side_effect=bar_factory):
            optimizer.train(2)
            optimizer.train(1)
        self.assertEqual(len(calls), 33)
        self.assertEqual([(bar.initial, bar.total, bar.n) for bar in bars], [(0, 2, 2), (2, 3, 3)])
        self.assertIn('Bee Epoch 3/3', stream.getvalue())
        self.assertIn(f'CI={optimizer.currentValue:.8g}', bars[-1].postfix)
        self.assertIn(f'bestCI={optimizer.bestValue:.8g}', bars[-1].postfix)
        self.assertIn('p=0.8', bars[-1].postfix)
        self.assertEqual(stream.getvalue().count('\n'), 2)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_sites_and_cpu_history(self):
        optimizer = self.make(ToyModel(device='cuda'))
        optimizer.train(2, showProgress=False)
        self.assertEqual(optimizer.positions.device.type, 'cuda')
        self.assertEqual(optimizer.history[0]['positions'].device.type, 'cpu')
        self.assertEqual(optimizer.history[0]['evaluations']['positions'].device.type, 'cpu')


@unittest.skipUnless(importlib.util.find_spec('qucumber'), 'QuCumber is not installed')
class BeeRBMTests(unittest.TestCase):
    def test_actual_rbm_ci_all_weights_biases_and_changed_channel(self):
        from models.nn_state import Model
        from utils.algebra import applyChannel_toPure
        from utils.channels import getDepolKraus
        from utils.entropies import coherentInformation
        torch.manual_seed(21)
        model = Model(dict(m=1, n=3, encoding='d-ary', modelType='RBM', modelSpec={'nh': 12}, p=0.063))
        target = torch.tensor(0.063, dtype=torch.float64, requires_grad=True)
        model.problemConfig['p'] = target
        refs = list(model.getParams())
        flags = [parameter.requires_grad for parameter in refs]
        def ci(m):
            return coherentInformation(applyChannel_toPure(m.getState(), getDepolKraus(m.problemConfig['p']), 3))
        initial = float(ci(model).detach())
        optimizer = generateOptimizer(model, dict(optimizerType='Bee', n_sites=3, n_elite_sites=1,
                                                  n_foragers_site=4, n_foragers_elite=6, n_scouts=3,
                                                  initial_ngh=0.01, init_spread=0.1, seed=7), objective=ci)
        optimizer.train(4, showProgress=False)
        self.assertGreaterEqual(optimizer.bestValue, initial)
        self.assertAlmostEqual(optimizer.bestValue, float(ci(optimizer.getBestModel()).detach()))
        self.assertEqual(optimizer.history[-1]['positions'].shape, (3, 128))
        self.assertEqual(optimizer.history[-1]['evaluations']['positions'].shape, (17, 128))
        names = [item['name'] for item in optimizer.parameterInfo]
        for network in ('rbm_am', 'rbm_ph'):
            for field in ('weights', 'visible_bias', 'hidden_bias'):
                self.assertIn(f'{network}.{field}', names)
        native = [parameter for name in model.model.networks for parameter in getattr(model.model, name).parameters()]
        self.assertTrue(all(a is b is c for a, b, c in zip(refs, model.getParams(), native)))
        self.assertEqual([parameter.requires_grad for parameter in model.getParams()], flags)
        self.assertTrue(all(parameter.grad is None for parameter in model.getParams()))
        self.assertIsNone(target.grad)
        self.assertTrue(torch.isfinite(torch.autograd.grad(ci(model), target)[0]))
        model.problemConfig['p'] = 0.0631
        optimizer.refreshObjective()
        self.assertAlmostEqual(optimizer.bestValue, float(ci(optimizer.bestModel).detach()))
        self.assertEqual(optimizer.refreshHistory[-1]['p'], 0.0631)


if __name__ == '__main__':
    unittest.main()
