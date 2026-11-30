"""Growth-window decay timing, running waits, persistence, logs, and backend integration."""
import unittest

from optimizer import GradPolicy, ContinuationSummary as Summary, generateOptimizer
from test_bee_optimizer import ToyModel


def completed_stages():
    """Two actual p-stage waits: 2 epochs and 4 epochs, giving a running mean of 3."""
    return [Summary(0, .05, 0, event='initial'), Summary(2, .05, 2e-6, -1),
            Summary(2, .050002, 0, event='p_step'), Summary(6, .050002, 2e-6, -1),
            Summary(6, .050004, 0, event='p_step')]


class WindowDecayTests(unittest.TestCase):
    def policy(self, **kwargs):
        config = dict(growth_threshold=1e-6, target_ci=0, min_ci=0, window_decay=.9,
                      decay_patience=50, min_growth_threshold=1e-10)
        config.update(kwargs)
        return GradPolicy(**config)

    def test_dynamic_wait_must_exceed_twice_the_completed_mean(self):
        policy, history = self.policy(), completed_stages()
        history.append(Summary(12, .050004, 5e-7, -1))  # six elapsed; exactly 2*mean
        self.assertEqual(policy.checkIf_step(history), 0)
        self.assertEqual(policy.completedWindowWaits, [2, 4])
        self.assertEqual(policy.average_wait, 3)
        self.assertEqual(policy.decayHistory, [])
        history.append(Summary(13, .050004, 5e-7, -1))
        policy.checkIf_step(history)
        self.assertAlmostEqual(policy.current_growth_threshold, 9e-7)
        self.assertEqual(policy.decayHistory[0]['decay_mode'], 'dynamic')
        self.assertEqual(policy.decayHistory[0]['decay_after'], 6)
        self.assertEqual(policy.decayHistory[0]['waited_epochs'], 7)

    def test_dynamic_reductions_restart_the_wait_and_count_full_completed_stages(self):
        policy, history = self.policy(), completed_stages()
        for epoch in (13, 14, 19, 20):
            history.append(Summary(epoch, .050004, 5e-7, -1))
            policy.checkIf_step(history)
        self.assertEqual([event['epoch'] for event in policy.decayHistory], [13, 20])
        self.assertAlmostEqual(policy.current_growth_threshold, 8.1e-7)
        history.append(Summary(21, .050004, 1e-6, -1))
        self.assertGreater(policy.checkIf_step(history), 0)
        history.append(Summary(21, .050005, 0, event='p_step'))
        policy.checkIf_step(history)
        self.assertEqual(policy.completedWindowWaits, [2, 4, 15])
        self.assertEqual(policy.average_wait, 7)  # the last stage includes both decay waits
        self.assertAlmostEqual(policy.current_growth_threshold, 8.1e-7)

    def test_bootstrap_and_fixed_modes_use_configured_patience(self):
        bootstrap = self.policy(decay_patience=4)
        history = [Summary(0, .05, 0, event='initial')]
        for epoch in range(1, 9):
            history.append(Summary(epoch, .05, 0, -1))
            bootstrap.checkIf_step(history)
        self.assertEqual([event['epoch'] for event in bootstrap.decayHistory], [4, 8])
        self.assertTrue(all(event['decay_mode'] == 'bootstrap' for event in bootstrap.decayHistory))
        fixed = self.policy(dynamic_window_decay=False, decay_patience=10)
        history = completed_stages()
        history.append(Summary(13, .050004, 0, -1))
        fixed.checkIf_step(history)
        self.assertEqual(fixed.average_wait, 3)
        self.assertEqual(fixed.decayHistory, [])
        history.append(Summary(16, .050004, 0, -1))
        fixed.checkIf_step(history)
        self.assertEqual(fixed.decayHistory[0]['decay_mode'], 'fixed')

    def test_floor_and_disable_stop_further_reductions(self):
        floor = self.policy(dynamic_window_decay=False, decay_patience=2, min_growth_threshold=7e-7)
        history = [Summary(0, .05, 0, event='initial')]
        for epoch in range(1, 15):
            history.append(Summary(epoch, .05, 0, -1))
            floor.checkIf_step(history)
        self.assertEqual(floor.current_growth_threshold, 7e-7)
        self.assertEqual(len(floor.decayHistory), 4)
        disabled = self.policy(decay_patience=None)
        disabled.checkIf_step(history)
        self.assertEqual(disabled.current_growth_threshold, disabled.growth_threshold)
        self.assertEqual(disabled.decayHistory, [])

    def test_new_p_keeps_the_window_and_resets_its_wait_clock(self):
        policy = self.policy(decay_patience=4)
        history = [Summary(0, .05, 0, event='initial'), Summary(4, .05, 0, -1)]
        policy.checkIf_step(history)
        history.extend([Summary(5, .05, 1e-6, -1), Summary(5, .050001, 0, event='p_step'),
                        Summary(15, .050001, 0, -1)])
        policy.checkIf_step(history)
        self.assertAlmostEqual(policy.current_growth_threshold, 9e-7)
        self.assertEqual(policy.average_wait, 5)
        self.assertEqual(len(policy.decayHistory), 1)  # exactly twice the mean is still waiting
        history.append(Summary(16, .050001, 0, -1))
        policy.checkIf_step(history)
        self.assertEqual([event['epoch'] for event in policy.decayHistory], [4, 16])

    def test_rechecks_reconstruction_and_separate_histories_do_not_double_decay(self):
        policy, history = self.policy(), completed_stages()
        history.append(Summary(13, .050004, 5e-7, -1))
        policy.checkIf_step(history)
        logs = list(policy.windowHistory), list(policy.decayHistory)
        for _ in range(3):
            policy.checkIf_step(tuple(history))
        self.assertEqual((policy.windowHistory, policy.decayHistory), logs)
        reconstructed = self.policy()
        reconstructed.checkIf_step(history)
        self.assertEqual(reconstructed.windowHistory, policy.windowHistory)
        # Equal initial values, independent summary objects: a different run.
        separate = [Summary(0, .05, 0, event='initial'), Summary(1, .05, 0, -1)]
        policy.checkIf_step(separate)
        self.assertEqual(policy.current_growth_threshold, policy.growth_threshold)
        self.assertIsNone(policy.average_wait)
        policy.checkIf_step(history)
        self.assertEqual((policy.windowHistory, policy.decayHistory), logs)

    def test_existing_ci_slope_and_ceiling_gates_still_apply(self):
        for extra, ci, slope, reason in [({'min_ci': .1}, 1e-5, -1, 'below_min_ci'),
                                       ({'target_ci': .1}, 1e-5, -1, 'at_target'),
                                       ({}, 1e-5, 0, 'nonnegative_slope'),
                                       ({'max_p': .05}, 0, -1, 'at_max_p')]:
            with self.subTest(reason=reason):
                policy = self.policy(decay_patience=2, **extra)
                history = [Summary(0, .05, 0, event='initial'), Summary(10, .05, ci, slope)]
                self.assertEqual(policy.checkIf_step(history), 0)
                self.assertEqual(policy.decayHistory, [])
                self.assertEqual(policy.windowHistory[-1]['reason'], reason)

    def test_invalid_configuration_is_rejected_and_multiplier_has_requested_meaning(self):
        for options in ({'dynamic_window_decay': 1}, {'window_decay': 0}, {'window_decay': 1},
                        {'window_decay': True}, {'window_decay': float('nan')},
                        {'decay_patience': True}, {'decay_patience': 0},
                        {'min_growth_threshold': 0}, {'min_growth_threshold': 1}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                self.policy(**options)
        default = GradPolicy()
        self.assertTrue(default.dynamic_window_decay)
        self.assertEqual(default.window_decay, .9)
        self.assertEqual(default.min_growth_threshold, default.growth_threshold/1000)

    def test_slow_ci_gain_resumes_p_progress_without_extra_scheduler_evaluations(self):
        for enabled in (False, True):
            with self.subTest(decay=enabled):
                model, calls = ToyModel(), []
                model.problemConfig['p'] = .05

                def ci(m):
                    calls.append(1)
                    return m.getState()-2*m.problemConfig['p']
                policy = GradPolicy(growth_threshold=1e-4, target_ci=1e-6, min_ci=1e-6,
                                    max_step=.001, window_decay=.5,
                                    decay_patience=4 if enabled else None, min_growth_threshold=1e-7)
                optimizer = generateOptimizer(model, {'optimizerType': 'Adam', 'lr': 1e-6},
                                              objective=ci, continuationPolicy=policy)
                optimizer.train(10, showProgress=False)
                optimizer.train(20, showProgress=False)
                self.assertEqual(len(policy.windowHistory), 30)
                self.assertEqual(len(calls), 90+2*len(optimizer.pHistory))
                self.assertEqual(optimizer.pGradientEvaluations, 30)
                if enabled:
                    self.assertTrue(policy.decayHistory)
                    self.assertTrue(optimizer.pHistory)
                else:
                    self.assertEqual(policy.decayHistory, [])
                    self.assertEqual(optimizer.pHistory, [])


if __name__ == '__main__':
    unittest.main()
