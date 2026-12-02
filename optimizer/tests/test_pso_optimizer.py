"""PSO dynamics, reproducibility, population history, objective changes, and RBM CI."""
from copy import deepcopy
import importlib.util
import unittest
from unittest.mock import patch

import torch

from optimizer.factory import generateOptimizer
from optimizer.pso_optimizer import PSOOptimizer


class ToyModel:
    """A small FF model exposing live parameters and an absolute Torch setter."""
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


class PSOTests(unittest.TestCase):
    def make(self, model=None, function=objective, **kwargs):
        return generateOptimizer(model or ToyModel(),
                                 dict(optimizerType='PSO', num_particles=8, seed=7, **kwargs),
                                 objective=function)

    def assert_record_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for name in left:
            if isinstance(left[name], torch.Tensor):
                torch.testing.assert_close(left[name], right[name], rtol=0, atol=0)
            else:
                self.assertEqual(left[name], right[name], name)

    def test_constructor_defaults_and_no_objective_or_model_mutation(self):
        model = ToyModel()
        starting = model.params[0].detach().clone()
        called = []
        config = {'optimizerType': 'PSO', 'seed': 23}
        optimizer = generateOptimizer(model, config, objective=lambda m: called.append(m))
        self.assertEqual(optimizer.positions.shape, (100, 1))
        self.assertEqual(optimizer.optimConfig['inertial_weight'], 0.9)
        self.assertIsNone(optimizer.optimConfig['init_spread'])
        self.assertIsNone(optimizer.particleValues)
        self.assertIsNone(optimizer.bestValue)
        self.assertIsNone(optimizer.initialState)
        self.assertEqual(called, [])
        torch.testing.assert_close(model.params[0], starting)
        torch.testing.assert_close(optimizer.positions[0], starting.flatten())
        config['num_particles'] = 1
        self.assertEqual(optimizer.optimConfig['num_particles'], 100)

    def test_invalid_config_fields_types_and_ranges(self):
        cases = [({'num_particles': 0}, ValueError), ({'num_particles': True}, TypeError),
                 ({'num_particles': 3.0}, TypeError), ({'inertial_weight': -0.1}, ValueError),
                 ({'cognitive_coefficient': True}, TypeError), ({'social_coefficient': float('nan')}, ValueError),
                 ({'min_param_value': 1, 'max_param_value': 1}, ValueError),
                 ({'min_param_value': -1e308, 'max_param_value': 1e308}, ValueError),
                 ({'max_param_value': float('inf')}, ValueError), ({'init_spread': -1}, ValueError),
                 ({'max_velocity': -1}, ValueError), ({'max_velocity': '1'}, TypeError),
                 ({'seed': -1}, ValueError), ({'seed': 2**64}, ValueError),
                 ({'seed': False}, TypeError), ({'seed': 1.0}, TypeError),
                 ({'hyperparams': {}}, ValueError), ({'lr': 0.1}, ValueError),
                 ({'backprop_through_updates': True}, ValueError)]
        for fields, error in cases:
            with self.subTest(fields=fields), self.assertRaises(error):
                generateOptimizer(ToyModel(), {'optimizerType': 'PSO', **fields}, objective=objective)
        with self.assertRaises(ValueError):
            PSOOptimizer(ToyModel(), {'optimizerType': 'Adam'})
        with self.assertRaises(TypeError):
            PSOOptimizer(ToyModel(), [])
        with self.assertRaises(TypeError):
            PSOOptimizer(ToyModel(), {'optimizerType': 'PSO', 1: 2})
        with self.assertRaises(TypeError):
            self.make(function=5)

    def test_parameter_and_protocol_validation(self):
        for kind, error in [('empty', ValueError), ('duplicate', ValueError), ('complex', TypeError),
                            ('integer', TypeError), ('nonleaf', TypeError), ('nonfinite', ValueError),
                            ('mixed', ValueError), ('empty_tensor', ValueError)]:
            model = ToyModel()
            p = model.params[0]
            cases = {'empty': [], 'duplicate': [p, p], 'complex': [p.detach().to(torch.complex128)],
                     'integer': [torch.ones(1, dtype=torch.int64)], 'nonleaf': [p.clone()],
                     'nonfinite': [torch.tensor(float('inf'))],
                     'mixed': [p, torch.ones(1, dtype=torch.float32)], 'empty_tensor': [torch.empty(0)]}
            model.params = cases[kind]
            with self.subTest(kind=kind), self.assertRaises(error):
                self.make(model)
        model = ToyModel()
        model.setParams = None
        with self.assertRaises(TypeError):
            self.make(model)
        model = ToyModel()
        model.parameterNames = []
        with self.assertRaises(ValueError):
            self.make(model)

    def test_initial_bounds_spread_and_velocity_cap(self):
        model = ToyModel(0.95)
        optimizer = self.make(model, min_param_value=0.8, max_param_value=1,
                              init_spread=0.2, max_velocity=0.03)
        torch.testing.assert_close(optimizer.positions[0], torch.tensor([0.95], dtype=torch.float64))
        self.assertTrue(((optimizer.positions >= 0.8) & (optimizer.positions <= 1)).all())
        self.assertLessEqual(float(optimizer.velocities.abs().max()), 0.03)
        optimizer.train(20, showProgress=False)
        self.assertTrue(((optimizer.positions >= 0.8) & (optimizer.positions <= 1)).all())
        with self.assertRaises(ValueError):
            self.make(ToyModel(-0.3), min_param_value=0, max_param_value=1)
        with self.assertRaises(ValueError):
            self.make(min_param_value=-1e100, max_param_value=1e100,
                      model=self._float_model())

    @staticmethod
    def _float_model():
        model = ToyModel()
        model.model.float()
        model.params = list(model.model.parameters())
        return model

    def test_private_seed_reproduces_training_without_consuming_global_rng(self):
        first_model, second_model = ToyModel(), ToyModel()
        global_state = torch.get_rng_state().clone()
        a, b = self.make(first_model), self.make(second_model)
        a.train(4, showProgress=False)
        torch.rand(20)  # Unrelated draws must not change b's local stream.
        torch.set_rng_state(global_state)
        b.train(4, showProgress=False)
        torch.testing.assert_close(torch.get_rng_state(), global_state, rtol=0, atol=0)
        for left, right in zip(a.history, b.history):
            self.assert_record_equal(left, right)
        model = ToyModel()
        global_state = torch.get_rng_state().clone()
        random_seeded = generateOptimizer(model, {'optimizerType': 'PSO'})
        self.assertIsInstance(random_seeded.seed, int)
        torch.testing.assert_close(torch.get_rng_state(), global_state, rtol=0, atol=0)

    def test_velocity_equation_uses_previous_global_and_personal_memories(self):
        optimizer = generateOptimizer(ToyModel(target=0.75),
                                      dict(optimizerType='PSO', num_particles=2, seed=7,
                                           inertial_weight=0.5, cognitive_coefficient=1,
                                           social_coefficient=2, min_param_value=-2, max_param_value=2),
                                      objective=objective)
        optimizer.positions = torch.tensor([[-0.5], [0.5]], dtype=torch.float64)
        optimizer.personalBestPositions = torch.tensor([[0.0], [0.75]], dtype=torch.float64)
        optimizer.bestPosition = torch.tensor([0.75], dtype=torch.float64)
        optimizer.refreshObjective()
        optimizer.velocities = torch.tensor([[0.2], [-0.2]], dtype=torch.float64)
        personal_random = torch.tensor([[0.4], [0.8]], dtype=torch.float64)
        social_random = torch.tensor([[0.2], [0.6]], dtype=torch.float64)
        # First: .5*.2 + .4*(0-(-.5)) + 2*.2*(.75-(-.5)) = .8.
        # Second: .5*(-.2) + .8*(.75-.5) + 2*.6*(.75-.5) = .4.
        with patch.object(optimizer, '_random', side_effect=[personal_random, social_random]):
            optimizer.step()
        torch.testing.assert_close(optimizer.velocities, torch.tensor([[0.8], [0.4]], dtype=torch.float64))
        torch.testing.assert_close(optimizer.positions, torch.tensor([[0.3], [0.9]], dtype=torch.float64))
        torch.testing.assert_close(optimizer.personalBestPositions, torch.tensor([[0.3], [0.75]], dtype=torch.float64))
        self.assertEqual(optimizer.bestValue, 0)
        self.assertAlmostEqual(optimizer.model.getState().item(), 0.9)

    def test_boundary_clipping_zeros_only_coordinates_that_cross(self):
        optimizer = generateOptimizer(ToyModel(0), dict(optimizerType='PSO', num_particles=2,
                                      seed=7, inertial_weight=1, cognitive_coefficient=0,
                                      social_coefficient=0, min_param_value=-1, max_param_value=1,
                                      max_velocity=0.3), objective=objective)
        optimizer.positions = torch.tensor([[0.9], [-0.1]], dtype=torch.float64)
        optimizer.personalBestPositions = optimizer.positions.clone()
        optimizer.refreshObjective()
        optimizer.velocities = torch.tensor([[10.0], [-10.0]], dtype=torch.float64)
        optimizer.step()
        torch.testing.assert_close(optimizer.positions, torch.tensor([[1.0], [-0.4]], dtype=torch.float64))
        torch.testing.assert_close(optimizer.velocities, torch.tensor([[0.0], [-0.3]], dtype=torch.float64))

    def test_converges_on_known_quadratic_maximum(self):
        optimizer = generateOptimizer(ToyModel(-0.8, target=0.733),
                                      dict(optimizerType='PSO', num_particles=24, seed=3,
                                           min_param_value=-1, max_param_value=1,
                                           inertial_weight=0.7, cognitive_coefficient=1.4,
                                           social_coefficient=1.4, max_velocity=0.2), objective=objective)
        optimizer.train(70, showProgress=False)
        self.assertGreater(optimizer.bestValue, -1e-10)
        self.assertAlmostEqual(optimizer.bestPosition.item(), 0.733, delta=1e-5)
        self.assertEqual([r['best_objective'] for r in optimizer.history],
                         sorted(r['best_objective'] for r in optimizer.history))

    def test_pattern_search_polls_fixed_center_and_commits_partial_last_poll(self):
        model = ToyModel(value=0, width=2)
        optimizer = self.make(model, function=lambda m: m.getState(), init_spread=0,
                              min_param_value=0, max_param_value=1, max_velocity=0)
        optimizer.train(1, showProgress=False)
        record = deepcopy(optimizer.history[0])
        rng = optimizer._generator.get_state()

        trace = optimizer.pattern_search(mesh_start=0.5, mesh_stop=0.125, max_evaluations=4)

        # From the origin, all three feasible moves tie. Coordinate 0 wins.
        # From (0.5, 0, 0), the remaining evaluation moves coordinate 1 by 1.
        self.assertEqual(trace['pattern_evaluation_rates'].tolist(), [0.5, 0.5, 0.5, 1.5])
        self.assertEqual(trace['pattern_evaluation_counts'].tolist(), [0, 3, 4])
        self.assertEqual(trace['pattern_best_rate_by_poll'].tolist(), [0, 0.5, 1.5])
        self.assertEqual(trace['pattern_mesh_by_poll'].tolist(), [0.5, 1])
        self.assertEqual(trace['pattern_stop'], 'evaluation budget')
        self.assertEqual(optimizer.bestPosition.tolist(), [0.5, 1, 0])
        self.assertEqual(optimizer.getBestModel().getState().item(), 1.5)
        self.assertEqual(optimizer.currentValue, 0)
        self.assertEqual(model.getState().item(), 0)
        for live, saved in [('positions', 'positions'), ('velocities', 'velocities'),
                            ('personalBestPositions', 'personal_best_positions'),
                            ('personalBestValues', 'personal_best_objectives'),
                            ('particleValues', 'particle_objectives')]:
            torch.testing.assert_close(getattr(optimizer, live), record[saved])
        torch.testing.assert_close(optimizer._generator.get_state(), rng)
        self.assertEqual(optimizer.epoch, 1)
        optimizer.train(1, showProgress=False)
        self.assert_record_equal(optimizer.history[0], record)
        self.assertEqual(optimizer.history[1]['best_objective'], 1.5)
        self.assertEqual(optimizer.bestValue, 1.5)

    def test_pattern_search_keeps_equal_incumbent_and_stops_at_mesh_tolerance(self):
        optimizer = self.make(ToyModel(0.5), function=lambda m: 1.0, init_spread=0,
                              min_param_value=0, max_param_value=1)
        optimizer.step()
        trace = optimizer.pattern_search(mesh_start=0.25, mesh_stop=0.125, max_evaluations=8)
        self.assertEqual(optimizer.bestPosition.item(), 0.5)
        self.assertEqual(trace['pattern_mesh_by_poll'].tolist(), [0.25, 0.125])
        self.assertEqual(trace['pattern_evaluation_counts'].tolist(), [0, 2, 4])
        self.assertEqual(trace['pattern_stop'], 'mesh tolerance')

    def test_pattern_search_failure_after_an_improvement_preserves_optimizer(self):
        optimizer = self.make(ToyModel(0, target=1), init_spread=0,
                              min_param_value=0, max_param_value=2)
        optimizer.step()
        record = deepcopy(optimizer.history[0])
        for failure, error in [(float('nan'), FloatingPointError),
                               (RuntimeError('failed objective'), RuntimeError)]:
            with self.subTest(failure=failure):
                # The first poll succeeds; the second poll fails.
                with patch.object(optimizer, 'objective', side_effect=[-0.25, failure]) as score:
                    with self.assertRaises(error):
                        optimizer.pattern_search(mesh_start=0.5, mesh_stop=0.125, max_evaluations=2)
                self.assertEqual(score.call_count, 2)
                self.assertEqual(optimizer.bestValue, -1)
                self.assertEqual(optimizer.bestPosition.item(), 0)
                self.assertEqual(optimizer.getBestModel().getState().item(), 0)
                self.assertEqual(optimizer.model.getState().item(), 0)
                self.assertEqual(optimizer.epoch, 1)
                self.assert_record_equal(optimizer.history[0], record)

    def test_current_population_and_best_so_far_are_distinct(self):
        optimizer = generateOptimizer(ToyModel(0.3, target=0.3),
                                      dict(optimizerType='PSO', num_particles=1, seed=7,
                                           inertial_weight=1, cognitive_coefficient=0,
                                           social_coefficient=0), objective=objective)
        optimizer.velocities.fill_(1)
        record = optimizer.step()
        self.assertEqual(optimizer.bestValue, 0)
        self.assertEqual(record['objective_before'], 0)
        self.assertAlmostEqual(record['objective'], -1)
        self.assertAlmostEqual(optimizer.model.getState().item(), 1.3)
        self.assertAlmostEqual(optimizer.bestModel.getState().item(), 0.3)
        self.assertEqual(float(optimizer.personalBestValues[0]), 0)
        self.assertEqual(record['objective_std'], 0)
        torch.testing.assert_close(record['parameter_variance'], torch.zeros(1, dtype=torch.float64))

    def test_ties_keep_incumbent_model_and_personal_weight_values(self):
        optimizer = self.make(function=lambda m: 1.0)
        original_personal = optimizer.personalBestPositions.clone()
        optimizer.step()
        best_model = optimizer.bestModel
        optimizer.step()
        self.assertIs(optimizer.bestModel, best_model)
        torch.testing.assert_close(optimizer.personalBestPositions, original_personal)

    def test_history_is_detached_complete_and_independent_of_later_state(self):
        optimizer = self.make()
        record = optimizer.step()
        saved, initial = deepcopy(record), deepcopy(optimizer.initialState)
        torch.testing.assert_close(record['particle_objectives'], -(record['positions'][:, 0] - 0.8).square())
        torch.testing.assert_close(record['personal_best_objectives'],
                                   -(record['personal_best_positions'][:, 0] - 0.8).square())
        torch.testing.assert_close(record['parameter_mean'], record['positions'].mean(dim=0))
        torch.testing.assert_close(record['parameter_variance'], record['positions'].var(dim=0, unbiased=False))
        self.assertEqual(record['loss'], -record['objective'])
        for value in record.values():
            if isinstance(value, torch.Tensor):
                self.assertFalse(value.requires_grad)
                self.assertIsNone(value.grad_fn)
                self.assertEqual(value.device.type, 'cpu')
        optimizer.train(3, showProgress=False)
        self.assert_record_equal(record, saved)
        self.assert_record_equal(optimizer.initialState, initial)
        self.assertEqual(optimizer.initialState['epoch'], 0)
        self.assertEqual([r['epoch'] for r in optimizer.history], [1, 2, 3, 4])

    def test_multiple_tensors_have_named_flat_ranges_and_stable_particle_order(self):
        model = ToyModel(width=2)
        optimizer = self.make(model, max_velocity=0)
        initial = optimizer.positions.clone()
        native_refs = list(model.model.parameters())
        record = optimizer.step()
        torch.testing.assert_close(record['positions'], initial)
        self.assertEqual([(p['name'], p['shape'], p['start'], p['stop']) for p in optimizer.parameterInfo],
                         [('weight', (1, 2), 0, 2), ('bias', (1,), 2, 3)])
        torch.testing.assert_close(record['particle_objectives'], -(initial.sum(dim=1) - 0.8).square())
        self.assertTrue(all(a is b for a, b in zip(native_refs, model.getParams())))

    def test_objective_call_counts_zero_epochs_and_repeated_train(self):
        calls = []
        optimizer = self.make(function=lambda m: (calls.append(1), objective(m))[1])
        history = optimizer.train(0, showProgress=False)
        self.assertEqual(history, [])
        self.assertEqual(calls, [])
        self.assertIs(history, optimizer.train(2, showProgress=False))
        self.assertEqual(len(calls), 8 * 3)
        self.assertIs(history, optimizer.train(1, showProgress=False))
        self.assertEqual(len(calls), 8 * 4)
        self.assertEqual(optimizer.epoch, 3)

    def test_no_backward_or_gradient_mutation(self):
        target = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
        target.grad = torch.tensor(9.0, dtype=torch.float64)
        model = ToyModel(target=target)
        parameter = model.params[0]
        parameter.grad = torch.full_like(parameter, 4)
        parameter.register_hook(lambda g: self.fail('PSO must not call backward.'))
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

    def test_zero_spread_and_zero_speed_are_valid_stationary_runs(self):
        optimizer = self.make(init_spread=0)
        optimizer.train(2, showProgress=False)
        torch.testing.assert_close(optimizer.positions, torch.full_like(optimizer.positions, 0.3))
        self.assertEqual(optimizer.epoch, 2)
        torch.testing.assert_close(optimizer.history[-1]['parameter_variance'], torch.zeros(1, dtype=torch.float64))

    def test_invalid_objective_outputs_do_not_publish_or_move(self):
        cases = [(lambda m: True, TypeError), (lambda m: complex(1), TypeError),
                 (lambda m: torch.ones(1), ValueError), (lambda m: torch.tensor(1), TypeError),
                 (lambda m: torch.tensor(1j), TypeError), (lambda m: float('nan'), FloatingPointError),
                 (lambda m: torch.tensor(float('inf')), FloatingPointError), (None, ValueError)]
        for function, error in cases:
            optimizer = self.make(function=function)
            before, rng = optimizer._pack_parameters(), optimizer._generator.get_state()
            with self.subTest(error=error), self.assertRaises(error):
                optimizer.step()
            torch.testing.assert_close(optimizer._pack_parameters(), before)
            torch.testing.assert_close(optimizer._generator.get_state(), rng)
            self.assertIsNone(optimizer.particleValues)
            self.assertIsNone(optimizer.bestValue)
            self.assertIsNone(optimizer.initialState)
            self.assertEqual(optimizer.history, [])
            self.assertEqual(optimizer.epoch, 0)
        self.assertEqual(self.make(function=lambda m: 1).step()['objective'], 1)

    def test_failed_moved_particle_restores_rng_and_retry_matches_clean_run(self):
        calls = 0
        def failing(m):
            nonlocal calls
            calls += 1
            if calls == 10:  # All eight initial particles and one moved particle succeeded.
                raise RuntimeError('candidate failed')
            return objective(m)
        optimizer = self.make(function=failing)
        positions, velocities = optimizer.positions.clone(), optimizer.velocities.clone()
        with self.assertRaisesRegex(RuntimeError, 'candidate failed'):
            optimizer.step()
        torch.testing.assert_close(optimizer.positions, positions)
        torch.testing.assert_close(optimizer.velocities, velocities)
        self.assertAlmostEqual(optimizer.model.getState().item(), 0.3)
        optimizer.objective = objective
        optimizer.step()
        clean = self.make()
        clean.step()
        self.assert_record_equal(optimizer.history[0], clean.history[0])

    def test_later_failure_and_nonfinite_velocity_leave_cached_state_unchanged(self):
        optimizer = self.make()
        optimizer.step()
        previous = deepcopy(optimizer.history[-1])
        best_model = optimizer.bestModel
        original = optimizer._pack_parameters()
        rng = optimizer._generator.get_state()
        optimizer.objective = lambda m: float('nan')
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        self.assert_record_equal(previous, optimizer.history[-1])
        self.assertEqual(len(optimizer.history), 1)
        self.assertIs(optimizer.bestModel, best_model)
        torch.testing.assert_close(optimizer.positions.cpu(), previous['positions'])
        torch.testing.assert_close(optimizer._pack_parameters(), original)
        torch.testing.assert_close(optimizer._generator.get_state(), rng)
        optimizer.objective = objective
        optimizer.velocities.fill_(torch.finfo(torch.float64).max)
        optimizer.optimConfig['inertial_weight'] = 2  # Force arithmetic overflow for this test.
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        self.assertEqual(optimizer.epoch, 1)
        torch.testing.assert_close(optimizer._generator.get_state(), rng)

    def test_refresh_rescores_current_personal_and_global_in_new_context(self):
        optimizer = self.make()
        optimizer.train(3, showProgress=False)
        old_records = deepcopy(optimizer.history)
        old_initial = deepcopy(optimizer.initialState)
        positions, personal = optimizer.positions.clone(), optimizer.personalBestPositions.clone()
        velocities, incumbent = optimizer.velocities.clone(), optimizer.bestPosition.clone()
        rng = optimizer._generator.get_state()
        optimizer.model.problemConfig['p'] = -0.73
        expected_current, expected_personal = -(positions[:, 0] + 0.73).square(), -(personal[:, 0] + 0.73).square()
        all_values = torch.cat([expected_current, expected_personal, -(incumbent + 0.73).square()])
        self.assertIsNone(optimizer.refreshObjective())
        torch.testing.assert_close(optimizer.positions, positions)
        torch.testing.assert_close(optimizer.velocities, velocities)
        torch.testing.assert_close(optimizer.particleValues, expected_current)
        torch.testing.assert_close(optimizer.personalBestValues, torch.maximum(expected_current, expected_personal))
        self.assertEqual(optimizer.bestValue, float(all_values.max()))
        self.assertEqual(optimizer.bestValue, float(objective(optimizer.bestModel).detach()))
        self.assertEqual(optimizer.bestModel.problemConfig['p'], -0.73)
        self.assertEqual(optimizer.currentP, -0.73)
        self.assertEqual(optimizer.currentValue, float(expected_current.max()))
        self.assertEqual(optimizer.objectiveVersion, 1)
        self.assertEqual(optimizer.epoch, 3)
        self.assert_record_equal(optimizer.initialState, old_initial)
        for before, after in zip(old_records, optimizer.history):
            self.assert_record_equal(before, after)
        torch.testing.assert_close(optimizer._generator.get_state(), rng)
        self.assertEqual(len(optimizer.refreshHistory), 1)
        self.assertEqual(optimizer.refreshHistory[0]['event'], 'refresh')
        self.assertEqual(optimizer.refreshHistory[0]['objective_version'], 1)
        optimizer.step()
        self.assertEqual(optimizer.history[-1]['objective_version'], 1)

    def test_refresh_before_first_update_and_call_count(self):
        calls = []
        optimizer = self.make(function=lambda m: (calls.append(1), objective(m))[1])
        optimizer.refreshObjective()
        self.assertEqual(len(calls), 17)
        self.assertEqual(optimizer.epoch, 0)
        self.assertEqual(optimizer.history, [])
        self.assertIsNone(optimizer.initialState)
        optimizer.step()
        self.assertEqual(len(calls), 25)
        self.assertEqual(optimizer.initialState['objective_version'], 1)

    def test_refresh_failure_preserves_state_and_all_logs(self):
        optimizer = self.make()
        optimizer.train(2, showProgress=False)
        values, personal = optimizer.particleValues.clone(), optimizer.personalBestValues.clone()
        current, best_model, original = optimizer.currentValue, optimizer.bestModel, optimizer._pack_parameters()
        calls = 0
        def failing(m):
            nonlocal calls
            calls += 1
            return float('nan') if calls == 11 else objective(m)
        optimizer.model.problemConfig['p'] = -0.73
        optimizer.objective = failing
        with self.assertRaises(FloatingPointError):
            optimizer.refreshObjective()
        torch.testing.assert_close(optimizer.particleValues, values)
        torch.testing.assert_close(optimizer.personalBestValues, personal)
        torch.testing.assert_close(optimizer._pack_parameters(), original)
        self.assertIs(optimizer.bestModel, best_model)
        self.assertEqual(optimizer.currentValue, current)
        self.assertEqual(optimizer.objectiveVersion, 0)
        self.assertEqual(optimizer.refreshHistory, [])
        self.assertEqual(optimizer.epoch, 2)

    def test_p_snapshots_are_detached_and_continuation_precedes_graphing(self):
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
        self.assertEqual(optimizer.history[0]['p'], 0.8)
        self.assertEqual(optimizer.history[0]['objective_version'], 0)
        self.assertEqual(optimizer.refreshHistory[0]['p'], -0.2)
        optimizer.model.problemConfig['p'] = torch.tensor([0.1, 0.2], requires_grad=True)
        self.assertEqual(optimizer._p_snapshot(), tuple(optimizer.model.problemConfig['p'].detach().tolist()))

    def test_best_model_copy_and_reconfiguration_are_independent(self):
        optimizer = self.make()
        optimizer.train(3, showProgress=False)
        saved = optimizer.getBestModel()
        self.assertIs(saved.getParams()[0], saved.model.weight)
        before = optimizer.bestPosition.clone()
        saved.setParams(before + 3)
        torch.testing.assert_close(optimizer.bestPosition, before)
        replacement = optimizer.updateOptimConfig({'optimizerType': 'PSO', 'num_particles': 4,
                                                    'seed': 3, 'init_spread': 0.1})
        self.assertIs(replacement.objective, optimizer.objective)
        self.assertEqual(replacement.epoch, 0)
        self.assertEqual(replacement.history, [])
        self.assertIsNone(replacement.particleValues)
        self.assertIsNot(replacement.model.getParams()[0], optimizer.model.getParams()[0])
        torch.testing.assert_close(replacement.positions[0], before)
        self.assertEqual(optimizer.epoch, 3)

    def test_external_parameter_replacement_is_rejected_before_scoring(self):
        optimizer = self.make()
        optimizer.model.params = [optimizer.parameters[0].detach().clone()]
        with self.assertRaises(RuntimeError):
            optimizer.step()
        self.assertEqual(optimizer.history, [])
        self.assertEqual(optimizer.epoch, 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_population_and_cpu_history(self):
        optimizer = self.make(ToyModel(device='cuda'), max_velocity=0.1)
        optimizer.train(2, showProgress=False)
        self.assertEqual(optimizer.positions.device.type, 'cuda')
        self.assertEqual(optimizer.history[0]['positions'].device.type, 'cpu')


@unittest.skipUnless(importlib.util.find_spec('qucumber'), 'QuCumber is not installed')
class PSORBMTests(unittest.TestCase):
    def test_real_rbm_uses_existing_state_channel_and_ci_code(self):
        from models.nn_state import Model
        from utils.algebra import applyChannel_toPure
        from utils.channels import getDepolKraus
        from utils.entropies import coherentInformation
        torch.manual_seed(21)
        model = Model(dict(m=1, n=1, encoding='bitstring', modelType='RBM', modelSpec={'nh': 3}, p=0.05))
        target = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
        model.problemConfig['p'] = target
        original_refs = list(model.getParams())
        flags = [p.requires_grad for p in original_refs]
        def ci(m):
            return coherentInformation(applyChannel_toPure(m.getState(), getDepolKraus(m.problemConfig['p']), 1))
        initial = float(ci(model).detach())
        optimizer = generateOptimizer(model, dict(optimizerType='PSO', num_particles=8, seed=7,
                                                  init_spread=0.1, max_velocity=0.05), objective=ci)
        optimizer.train(5, showProgress=False)
        self.assertGreaterEqual(optimizer.bestValue, initial)
        self.assertAlmostEqual(optimizer.bestValue, float(ci(optimizer.getBestModel()).detach()))
        self.assertEqual(optimizer.history[-1]['positions'].shape, (8, model.num_parameters))
        native = [p for name in model.model.networks for p in getattr(model.model, name).parameters()]
        self.assertTrue(all(a is b is c for a, b, c in zip(original_refs, model.getParams(), native)))
        self.assertEqual([p.requires_grad for p in model.getParams()], flags)
        self.assertTrue(all(p.grad is None for p in model.getParams()))
        self.assertIsNone(target.grad)
        self.assertTrue(torch.isfinite(torch.autograd.grad(ci(model), target)[0]))
        model.problemConfig['p'] = 0.06
        optimizer.refreshObjective()
        self.assertAlmostEqual(optimizer.bestValue, float(ci(optimizer.bestModel).detach()))
        self.assertEqual(optimizer.refreshHistory[-1]['p'], 0.06)


if __name__ == '__main__':
    unittest.main()
