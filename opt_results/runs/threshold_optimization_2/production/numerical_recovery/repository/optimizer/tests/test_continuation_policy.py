"""Policy decisions, fixed-weight p derivatives, and safe backend rescoring."""
from copy import deepcopy
import unittest

import torch

from optimizer import ContinuationPolicy, ContinuationSummary as Summary, GradPolicy, NaivePolicy, generateOptimizer
from test_bee_optimizer import ToyModel


def ci(model):
    return model.getState() - 2*model.problemConfig['p']


class PolicyTests(unittest.TestCase):
    def test_interface_is_abstract_and_empty_histories_wait(self):
        with self.assertRaises(TypeError):
            ContinuationPolicy()
        self.assertEqual(NaivePolicy().checkIf_step([]), 0)
        self.assertEqual(GradPolicy().checkIf_step([]), 0)

    def test_naive_interval_restarts_from_actual_p_change_and_respects_ceiling(self):
        policy = NaivePolicy(every_epochs=3, p_step=.01, max_p=.065)
        history = [Summary(0, .05, .1), Summary(2, .05, .2)]
        self.assertEqual(policy.checkIf_step(history), 0)
        history.append(Summary(3, .05, .2))
        self.assertEqual(policy.checkIf_step(history), .01)
        history.extend([Summary(3, .06, .1, event='p_step'), Summary(5, .06, .3)])
        self.assertEqual(policy.checkIf_step(history), 0)
        history.append(Summary(6, .06, .3))
        self.assertAlmostEqual(policy.checkIf_step(history), .005)
        history.append(Summary(6, .065, .1, event='p_step'))
        history.append(Summary(20, .065, .5))
        self.assertEqual(policy.checkIf_step(history), 0)

    def test_gradient_linear_prediction_growth_gate_and_actual_baseline(self):
        policy = GradPolicy(growth_threshold=.01, target_ci=.001, min_ci=.001, max_step=1)
        initial = Summary(0, .05, .002)
        self.assertEqual(policy.checkIf_step([initial, Summary(1, .05, .005, -2.)]), 0)
        grown = Summary(3, .05, .022, -2.)
        self.assertAlmostEqual(policy.checkIf_step([initial, grown]), (.022-.001)/2)
        # A nonlinear channel/changed incumbent actually returned .004, not .001.
        history = [initial, grown, Summary(3, .0605, .004, event='p_step'),
                   Summary(4, .0605, .009, -2.)]
        self.assertEqual(policy.checkIf_step(history), 0)

    def test_gradient_ci_and_slope_gates_and_step_caps(self):
        policy = GradPolicy(growth_threshold=1e-6, target_ci=1e-6, min_ci=.01, max_step=.002, max_p=.0631)
        initial = Summary(0, .063, 0)
        for value, slope in [(.005, -1), (.02, 0), (.02, 1), (.02, None)]:
            with self.subTest(ci=value, slope=slope):
                self.assertEqual(policy.checkIf_step([initial, Summary(1, .063, value, slope)]), 0)
        self.assertAlmostEqual(policy.checkIf_step([initial, Summary(1, .063, .02, -1)]), .0001)
        capped = GradPolicy(growth_threshold=1e-6, target_ci=0, min_ci=0, max_step=.002)
        self.assertEqual(capped.checkIf_step([initial, Summary(1, .063, .02, -1)]), .002)

    def test_invalid_configs_fail_on_construction(self):
        for constructor, kwargs in [(NaivePolicy, {'every_epochs': True}),
                                    (NaivePolicy, {'every_epochs': 0}),
                                    (NaivePolicy, {'p_step': -1}),
                                    (NaivePolicy, {'p_step': True}),
                                    (GradPolicy, {'growth_threshold': 0}),
                                    (GradPolicy, {'target_ci': float('nan')}),
                                    (GradPolicy, {'min_ci': '0.1'}),
                                    (GradPolicy, {'max_step': 0}),
                                    (GradPolicy, {'max_p': float('inf')})]:
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                constructor(**kwargs)


class RuntimeTests(unittest.TestCase):
    def make(self, kind='Adam', policy=None, objective=ci, model=None):
        model = model or ToyModel()
        model.problemConfig['p'] = .05
        config = {'optimizerType': kind}
        if kind == 'Adam':
            config['lr'] = .01
        elif kind == 'Bee':
            config.update(n_sites=3, n_elite_sites=1, n_foragers_site=2, n_foragers_elite=3,
                          n_scouts=1, init_spread=.1, seed=7)
        else:
            config.update(num_particles=3, init_spread=.1, seed=7)
        return generateOptimizer(model, config, objective=objective, continuationPolicy=policy)

    def test_none_adds_no_continuation_work_or_logs(self):
        optimizer = self.make()
        optimizer.train(2, showProgress=False)
        self.assertEqual(optimizer.currentP, .05)
        self.assertEqual(optimizer.continuationHistory, [])
        self.assertEqual(optimizer.pHistory, [])
        self.assertEqual(optimizer.pGradientEvaluations, 0)

    def test_naive_works_with_all_backends_and_repeated_train_calls(self):
        for kind in ('Adam', 'Bee', 'PSO'):
            with self.subTest(kind=kind):
                optimizer = self.make(kind, NaivePolicy(every_epochs=2, p_step=.001))
                optimizer.train(3, showProgress=False)
                optimizer.train(1, showProgress=False)
                self.assertEqual([row['epoch'] for row in optimizer.pHistory], [2, 4])
                self.assertAlmostEqual(optimizer.currentP, .052)
                for row, expected in zip(optimizer.history, [.05, .05, .051, .051]):
                    self.assertAlmostEqual(row['p'], expected)
                self.assertEqual(optimizer.objectiveVersion, 2)
                self.assertEqual(optimizer.pGradientEvaluations, 0)
                self.assertEqual(optimizer.continuationHistory[0].event, 'initial')
                self.assertEqual(optimizer.continuationHistory[0].epoch, 0)
                self.assertAlmostEqual(float(ci(optimizer.bestModel)), optimizer.bestValue)
                if kind != 'Adam':
                    self.assertEqual(len(optimizer.refreshHistory), 2)
                    self.assertEqual(optimizer.refreshHistory[-1]['p'], optimizer.currentP)

    def test_grad_policy_also_works_on_bee_and_pso_without_parameter_gradients(self):
        for kind in ('Bee', 'PSO'):
            with self.subTest(kind=kind):
                policy = GradPolicy(growth_threshold=1e-12, target_ci=0, min_ci=0, max_step=.001)
                optimizer = self.make(kind, policy)
                optimizer.train(3, showProgress=False)
                self.assertEqual(optimizer.pGradientEvaluations, 3)
                updates = [row for row in optimizer.continuationHistory if row.event == 'update']
                self.assertTrue(all(row.dci_dp == -2. for row in updates))
                self.assertGreater(len(optimizer.pHistory), 0)
                self.assertTrue(all(parameter.grad is None for parameter in optimizer.model.getParams()))

    def test_grad_policy_reaches_target_for_linear_ci_then_uses_post_step_baseline(self):
        policy = GradPolicy(growth_threshold=.005, target_ci=.1, min_ci=.1, max_step=1)
        optimizer = self.make(policy=policy)
        optimizer.train(3, showProgress=False)
        self.assertEqual(len(optimizer.pHistory), 3)
        self.assertEqual(optimizer.pGradientEvaluations, 3)
        for event in optimizer.pHistory:
            self.assertAlmostEqual(event['dci_dp'], -2.)
            self.assertAlmostEqual(event['predicted_ci'], .1)
            self.assertAlmostEqual(event['ci_after'], .1)
        self.assertAlmostEqual(optimizer.bestValue, .1)
        self.assertEqual([row.event for row in optimizer.continuationHistory],
                         ['initial', 'update', 'p_step', 'update', 'p_step', 'update', 'p_step'])

    def test_partial_gradient_matches_finite_difference_without_touching_live_grads(self):
        optimizer = self.make(objective=lambda m: m.getState() - m.problemConfig['p']**2)
        optimizer.step()
        parameters = list(optimizer.model.getParams())
        before = [parameter.detach().clone() for parameter in parameters]
        gradients = [parameter.grad.clone() for parameter in parameters]
        slope = optimizer.getPGradient()
        probe = optimizer.getBestModel()
        p, h = optimizer.currentP, 1e-6
        probe.problemConfig['p'] = p+h
        high = float(optimizer.objective(probe))
        probe.problemConfig['p'] = p-h
        low = float(optimizer.objective(probe))
        self.assertAlmostEqual(slope, (high-low)/(2*h), places=8)
        for parameter, weight, gradient in zip(parameters, before, gradients):
            torch.testing.assert_close(parameter, weight)
            torch.testing.assert_close(parameter.grad, gradient)
        self.assertEqual(optimizer.currentP, .05)

    def test_gradient_probe_and_p_change_use_model_channel_hook_and_failure_restores_it(self):
        class CachedChannel(ToyModel):
            def updateP(self, p):
                self.problemConfig['p'] = p
                self.kraus = torch.sqrt(1-torch.as_tensor(p, dtype=torch.float64))
        model = CachedChannel()
        model.updateP(.05)
        optimizer = self.make(model=model, objective=lambda m: m.getState() + m.kraus)
        optimizer.step()
        self.assertAlmostEqual(optimizer.getPGradient(), -.5/(.95**.5))
        optimizer.updateP(.06)
        self.assertAlmostEqual(float(model.kraus), .94**.5)
        before = optimizer.currentP, optimizer.bestValue, optimizer.objectiveVersion, deepcopy(optimizer.pHistory)
        with self.assertRaises(FloatingPointError):
            optimizer.updateP(2.)
        self.assertEqual((optimizer.currentP, optimizer.bestValue, optimizer.objectiveVersion,
                          optimizer.pHistory), before)
        self.assertEqual(model.problemConfig['p'], .06)
        self.assertAlmostEqual(float(model.kraus), .94**.5)

    def test_invalid_policy_step_never_changes_p(self):
        class Invalid(ContinuationPolicy):
            def checkIf_step(self, history):
                return float('nan')
        optimizer = self.make(policy=Invalid())
        with self.assertRaises(ValueError):
            optimizer.step()
        self.assertEqual(optimizer.epoch, 1)
        self.assertEqual(optimizer.currentP, .05)
        self.assertEqual(optimizer.pHistory, [])

    def test_scalar_only_and_disconnected_gradients_fail_clearly(self):
        optimizer = self.make(policy=NaivePolicy())
        optimizer.model.problemConfig['p'] = (.05, .06)
        with self.assertRaises(TypeError):
            optimizer.step()
        self.assertEqual(optimizer.epoch, 0)
        optimizer = self.make(objective=lambda m: m.getState() - float(m.problemConfig['p']))
        optimizer.step()
        with self.assertRaisesRegex(RuntimeError, 'Torch graph to p'):
            optimizer.getPGradient()


if __name__ == '__main__':
    unittest.main()
