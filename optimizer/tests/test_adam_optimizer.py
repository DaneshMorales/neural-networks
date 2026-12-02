"""Adam behavior, objective changes, and gradients through actual update rollouts."""
from copy import deepcopy
import importlib.util
import unittest

import torch

from optimizer import AdamOptimizer, generateOptimizer


class ScalarModel:
    """Small FF model exercising the public getParams/replaceParams protocol."""
    def __init__(self, value=0.3, target=0.8):
        self.model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.model.weight.fill_(value)
        self.params = list(self.model.parameters())
        self.problemConfig = {'p': target}

    def getParams(self):
        return self.params

    def replaceParams(self, parameters):
        self.params = list(parameters)
        self.model._parameters['weight'] = self.params[0]

    def getState(self):
        return self.model(torch.ones(1, dtype=torch.float64)).squeeze()


def objective(model):
    return -(model.getState() - model.problemConfig['p']).square()


class AdamTests(unittest.TestCase):
    def make(self, model=None, function=objective, **kwargs):
        return generateOptimizer(model or ScalarModel(),
                                 {'optimizerType': 'Adam', 'lr': 0.05, 'eps': 0.1, **kwargs},
                                 objective=function)

    def state_values(self, optimizer):
        return [{key: value.detach().clone() for key, value in optimizer.adam.state[p].items()}
                for p in optimizer.parameters]

    def test_matches_native_adam_and_preserves_normal_parameter_identity(self):
        optimizer = self.make()
        parameter = optimizer.parameters[0]
        oracle = torch.nn.Parameter(parameter.detach().clone())
        native = torch.optim.Adam([oracle], lr=0.05, eps=0.1, maximize=True)
        for _ in range(5):
            native.zero_grad()
            (-(oracle - 0.8).square().sum()).backward()
            native.step()
            record = optimizer.step()
            torch.testing.assert_close(parameter, oracle)
            self.assertIs(parameter, optimizer.model.getParams()[0])
            self.assertEqual(record['objective'], float(objective(optimizer.model).detach()))
        self.assertEqual(optimizer.epoch, 5)
        self.assertEqual(len(optimizer.history), 5)

    def test_defaults_normalization_and_input_config_independence(self):
        config = {'optimizerType': 'Adam', 'betas': [0.8, 0.95]}
        optimizer = generateOptimizer(ScalarModel(), config, objective=objective)
        self.assertEqual(optimizer.optimConfig['lr'], 0.001)
        self.assertEqual(optimizer.optimConfig['betas'], (0.8, 0.95))
        self.assertTrue(optimizer.adam.defaults['maximize'])
        config['betas'][0] = 0.1
        self.assertEqual(optimizer.optimConfig['betas'], (0.8, 0.95))

    def test_invalid_configs(self):
        cases = [({'learng_rate': 1}, ValueError), ({'hyperparams': {}}, ValueError),
                 ({'differentiable': True}, ValueError), ({'maximize': False}, ValueError),
                 ({'lr': -1}, ValueError), ({'lr': float('inf')}, ValueError),
                 ({'lr': True}, TypeError), ({'eps': float('nan')}, ValueError),
                 ({'weight_decay': -1}, ValueError), ({'betas': (1, 0.9)}, ValueError),
                 ({'betas': (0.9,)}, TypeError), ({'betas': (True, 0.9)}, TypeError),
                 ({'backprop_through_updates': 'True'}, TypeError),
                 ({'backprop_through_updates': True, 'foreach': True}, ValueError),
                 ({'backprop_through_updates': True, 'fused': True}, ValueError),
                 ({'fused': True, 'foreach': True}, ValueError),
                 ({'capturable': True}, ValueError), ({'fused': True}, ValueError)]
        for fields, error in cases:
            with self.subTest(fields=fields), self.assertRaises(error):
                self.make(**fields)
        with self.assertRaises(ValueError):
            AdamOptimizer(ScalarModel(), {'optimizerType': 'PSO'})

    def test_parameter_validation_and_missing_rebinding_protocol(self):
        model = ScalarModel()
        model.params *= 2
        with self.assertRaises(ValueError):
            self.make(model)
        model.params = []
        with self.assertRaises(ValueError):
            self.make(model)
        model = ScalarModel()
        model.replaceParams = None
        with self.assertRaises(TypeError):
            self.make(model, backprop_through_updates=True)

    def test_zero_epochs_and_absent_objective(self):
        optimizer = self.make(function=None)
        self.assertEqual(optimizer.train(0, showProgress=False), [])
        with self.assertRaises(ValueError):
            optimizer.step()
        self.assertEqual(optimizer.epoch, 0)

    def test_overshoot_retains_best_and_ties_keep_snapshot(self):
        optimizer = self.make(ScalarModel(0.3, 0.4), lr=10, eps=1e-8)
        record = optimizer.step()
        self.assertLess(record['objective'], record['objective_before'])
        self.assertAlmostEqual(optimizer.getBestModel().getState().item(), 0.3)
        stationary = self.make(lr=0)
        stationary.step()
        incumbent = stationary.bestModel
        stationary.step()
        self.assertIs(stationary.bestModel, incumbent)

    def test_history_records_are_numeric_and_repeated_train_accumulates(self):
        optimizer = self.make()
        history = optimizer.train(2, showProgress=False)
        self.assertIs(history, optimizer.train(3, showProgress=False))
        self.assertEqual([r['epoch'] for r in history], [1, 2, 3, 4, 5])
        self.assertTrue(all(not isinstance(v, torch.Tensor) for r in history for v in r.values()))
        self.assertTrue(all(r['loss'] == -r['objective'] for r in history))
        self.assertEqual([r['best_objective'] for r in history], sorted(r['best_objective'] for r in history))

    def test_snapshot_and_reconfiguration_are_independent(self):
        optimizer = self.make(backprop_through_updates=True)
        optimizer.train(2, showProgress=False)
        snapshot = optimizer.getBestModel()
        self.assertIs(snapshot.getParams()[0], snapshot.model.weight)
        self.assertTrue(snapshot.getParams()[0].is_leaf)
        old_value = optimizer.parameters[0].detach().clone()
        with torch.no_grad():
            snapshot.getParams()[0].add_(5)
        torch.testing.assert_close(optimizer.parameters[0], old_value)
        replacement = optimizer.updateOptimConfig({'optimizerType': 'Adam', 'lr': 0.01})
        self.assertEqual(replacement.epoch, 0)
        self.assertEqual(replacement.history, [])
        self.assertEqual(len(replacement.adam.state), 0)
        self.assertIs(replacement.objective, optimizer.objective)
        self.assertIsNot(replacement.parameters[0], optimizer.parameters[0])

    def test_bad_objective_outputs_fail_before_update(self):
        for function, error in [(lambda m: 1.0, TypeError),
                                (lambda m: m.getState().reshape(1), ValueError),
                                (lambda m: torch.tensor(1.0), RuntimeError),
                                (lambda m: m.getState() * float('nan'), FloatingPointError),
                                (lambda m: m.getState().to(torch.complex128), TypeError)]:
            optimizer = self.make(function=function)
            before = optimizer.parameters[0].detach().clone()
            with self.subTest(error=error), self.assertRaises(error):
                optimizer.step()
            torch.testing.assert_close(optimizer.parameters[0], before)
            self.assertEqual(optimizer.history, [])
            self.assertEqual(optimizer.epoch, 0)

    def test_nonfinite_gradient_does_not_run_adam(self):
        optimizer = self.make(ScalarModel(0), function=lambda m: m.getState().sqrt())
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        self.assertEqual(optimizer.parameters[0].item(), 0)
        self.assertEqual(len(optimizer.adam.state), 0)
        self.assertEqual(optimizer.history, [])

    def test_post_update_failure_does_not_publish_record_or_best(self):
        def function(model):
            value = objective(model)
            return value * float('nan') if model.getState().detach() > 0.4 else value
        optimizer = self.make(function=function, lr=1)
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        self.assertGreater(optimizer.parameters[0].item(), 0.4)
        self.assertEqual(optimizer.history, [])
        self.assertEqual(optimizer.epoch, 0)
        self.assertIsNone(optimizer.bestValue)
        self.assertAlmostEqual(optimizer.bestModel.getState().item(), 0.3)

    def test_unused_parameters_are_skipped_but_all_unused_is_error(self):
        model = ScalarModel()
        unused = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
        model.params.append(unused)
        optimizer = self.make(model)
        optimizer.step()
        self.assertEqual(unused.item(), 2)
        self.assertIsNone(optimizer.lastGradients[1])
        external = torch.tensor(2.0, requires_grad=True)
        optimizer = self.make(function=lambda m: external.square())
        with self.assertRaises(RuntimeError):
            optimizer.step()

    def test_refresh_uses_current_context_and_keeps_moment_values(self):
        optimizer = self.make(ScalarModel(0.3, 0.4), lr=10, eps=1e-8)
        optimizer.step()
        old_records = deepcopy(optimizer.history)
        moments = self.state_values(optimizer)
        # The current overshot iterate becomes optimal under this NEW target.
        optimizer.model.problemConfig['p'] = optimizer.model.getState().item()
        optimizer.refreshObjective()
        self.assertAlmostEqual(optimizer.bestValue, 0)
        self.assertEqual(optimizer.bestModel.problemConfig['p'], optimizer.model.problemConfig['p'])
        self.assertEqual(optimizer.objectiveVersion, 1)
        self.assertEqual(optimizer.epoch, 1)
        self.assertEqual(optimizer.history, old_records)
        for before, after in zip(moments, self.state_values(optimizer)):
            for key in before:
                torch.testing.assert_close(before[key], after[key])
        optimizer.step()
        self.assertEqual(optimizer.history[-1]['objective_version'], 1)

    def test_refresh_failure_keeps_cached_best_and_version(self):
        optimizer = self.make()
        optimizer.step()
        old_model, old_value = optimizer.bestModel, optimizer.bestValue
        optimizer.objective = lambda m: m.getState() * float('nan')
        with self.assertRaises(FloatingPointError):
            optimizer.refreshObjective()
        self.assertIs(optimizer.bestModel, old_model)
        self.assertEqual(optimizer.bestValue, old_value)
        self.assertEqual(optimizer.objectiveVersion, 0)

    def test_policy_order_and_objective_version(self):
        events = []
        class Continuation:
            def afterStep(self, optimizer):
                events.append(('continue', optimizer.epoch, optimizer.objectiveVersion))
                optimizer.model.problemConfig['p'] = -1
                optimizer.refreshObjective()
        class Graph:
            def start(self, optimizer):
                events.append('start')
            def afterStep(self, optimizer):
                events.append(('graph', optimizer.epoch, optimizer.objectiveVersion))
            def finish(self, optimizer):
                events.append('finish')
        optimizer = self.make()
        optimizer.continuationPolicy, optimizer.graphingPolicy = Continuation(), Graph()
        optimizer.train(1, showProgress=False)
        self.assertEqual(events, ['start', ('continue', 1, 0), ('graph', 1, 1), 'finish'])
        self.assertEqual(optimizer.history[0]['objective_version'], 0)

    def test_later_backward_reaches_the_supplied_gradient(self):
        optimizer = self.make(backprop_through_updates=True)
        optimizer.train(3, showProgress=False)
        gradient = optimizer.lastGradients[0]
        self.assertTrue(gradient.requires_grad)
        objective(optimizer.model).backward()
        self.assertIsNotNone(gradient.grad)
        self.assertTrue(torch.isfinite(gradient.grad).all())
        self.assertGreater(gradient.grad.abs().sum().item(), 0)

    def test_constant_gradient_can_be_a_tracked_update_input(self):
        optimizer = self.make(function=lambda m: m.getState(), backprop_through_updates=True)
        optimizer.step()
        gradient = optimizer.lastGradients[0]
        self.assertTrue(gradient.requires_grad)
        optimizer.objective(optimizer.model).backward()
        self.assertIsNotNone(gradient.grad)
        self.assertTrue(torch.isfinite(gradient.grad).all())

    def test_external_parameter_replacement_is_rejected_before_update(self):
        optimizer = self.make()
        optimizer.model.replaceParams([optimizer.parameters[0].clone()])
        with self.assertRaises(RuntimeError):
            optimizer.step()
        self.assertEqual(optimizer.epoch, 0)
        self.assertEqual(optimizer.history, [])

    def test_gradient_through_four_updates_matches_finite_differences(self):
        def rollout(value):
            optimizer = self.make(ScalarModel(value), backprop_through_updates=True)
            initial = optimizer.parameters[0]
            optimizer.train(4, showProgress=False)
            return objective(optimizer.model), initial
        value, initial = rollout(0.3)
        actual = torch.autograd.grad(value, initial)[0].item()
        delta = 1e-5
        numeric = (rollout(0.3 + delta)[0].item() - rollout(0.3 - delta)[0].item()) / (2 * delta)
        self.assertAlmostEqual(actual, numeric, delta=1e-5)

    def test_total_p_gradient_through_updates_matches_finite_differences(self):
        def rollout(target):
            optimizer = self.make(function=lambda m: -(m.getState() - target).square(),
                                  backprop_through_updates=True)
            optimizer.train(4, showProgress=False)
            return optimizer.objective(optimizer.model)
        target = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
        actual = torch.autograd.grad(rollout(target), target)[0].item()
        delta = 1e-5
        numeric = (rollout(0.8 + delta).item() - rollout(0.8 - delta).item()) / (2 * delta)
        self.assertAlmostEqual(actual, numeric, delta=1e-5)

    def test_detach_graph_preserves_state_and_allows_another_rollout(self):
        optimizer = self.make(backprop_through_updates=True, amsgrad=True, weight_decay=0.02)
        initial = optimizer.parameters[0]
        optimizer.train(3, showProgress=False)
        objective(optimizer.model).backward()
        old_gradient = initial.grad.clone()
        moments, history = self.state_values(optimizer), deepcopy(optimizer.history)
        values = [p.detach().clone() for p in optimizer.parameters]
        optimizer.detachUpdateGraph()
        self.assertIsNone(optimizer.lastGradients)
        self.assertTrue(all(p.is_leaf for p in optimizer.parameters))
        self.assertEqual(optimizer.history, history)
        for before, after in zip(moments, self.state_values(optimizer)):
            for key in before:
                torch.testing.assert_close(before[key], after[key])
        for before, after in zip(values, optimizer.parameters):
            torch.testing.assert_close(before, after)
        optimizer.train(2, showProgress=False)
        objective(optimizer.model).backward()
        torch.testing.assert_close(initial.grad, old_gradient)

    def test_normal_mode_does_not_accumulate_external_p_grad(self):
        target = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
        optimizer = self.make(function=lambda m: -(m.getState() - target).square())
        optimizer.train(2, showProgress=False)
        self.assertIsNone(target.grad)
        fixed_weight_ci = optimizer.objective(optimizer.model)
        self.assertTrue(torch.isfinite(torch.autograd.grad(fixed_weight_ci, target)[0]))


@unittest.skipUnless(importlib.util.find_spec('qucumber'), 'QuCumber is not installed')
class ModelIntegrationTests(unittest.TestCase):
    def make_model(self):
        from models.nn_state import Model
        torch.manual_seed(21)
        return Model(dict(m=1, n=1, encoding='bitstring', modelType='RBM', modelSpec={'nh': 3}))

    def test_real_rbm_ci_training_and_total_p_gradient(self):
        from utils.algebra import applyChannel_toPure
        from utils.channels import getDepolKraus
        from utils.entropies import coherentInformation
        for tracked in [False, True]:
            model = self.make_model()
            initial = list(model.getParams())
            p = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
            def ci(m):
                return coherentInformation(applyChannel_toPure(m.getState(), getDepolKraus(p), 1))
            optimizer = generateOptimizer(model, {'optimizerType': 'Adam', 'lr': 0.01,
                                                  'backprop_through_updates': tracked}, objective=ci)
            optimizer.train(5, showProgress=False)
            self.assertGreater(optimizer.bestValue, optimizer.history[0]['objective_before'])
            underlying = [p for name in model.model.networks
                          for p in getattr(model.model, name).parameters()]
            self.assertTrue(all(a is b for a, b in zip(underlying, model.getParams())))
            self.assertEqual(all(a is b for a, b in zip(initial, model.getParams())), not tracked)
            saved = optimizer.getBestModel()
            saved_native = [p for name in saved.model.networks
                            for p in getattr(saved.model, name).parameters()]
            self.assertTrue(all(a is b for a, b in zip(saved_native, saved.getParams())))
            self.assertTrue(all(t.is_leaf for t in saved.getParams()))
            if tracked:
                self.assertTrue(torch.isfinite(torch.autograd.grad(ci(model), p)[0]))

    def test_rebinding_method_is_generic_for_ff_modules_and_validates_before_mutation(self):
        from models.nn_state import Model
        model = Model.__new__(Model)
        model.model = torch.nn.Linear(2, 1, dtype=torch.float64)
        model.parameterModules = [model.model]
        model.params = list(model.model.parameters())
        original = list(model.params)
        with self.assertRaises(ValueError):
            model.replaceParams([torch.zeros(8, dtype=torch.float64), original[1]])
        self.assertTrue(all(a is b for a, b in zip(model.params, original)))
        updated = [p.clone() for p in original]
        model.replaceParams(updated)
        self.assertTrue(all(a is b for a, b in zip(model.model.parameters(), updated)))
        result = model.model(torch.ones(2, dtype=torch.float64)).sum()
        self.assertTrue(all(torch.isfinite(g).all() for g in torch.autograd.grad(result, original)))


if __name__ == '__main__':
    unittest.main()
