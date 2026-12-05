"""Sampling, p/CI alignment, tensor labels, and in-place display behavior."""
from copy import deepcopy
import unittest
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import torch

from optimizer import generateOptimizer
from optimizer.adam_plotter import AdamPlotter
from test_adam_optimizer import ScalarModel, objective


class PlotterTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def make(self, plotter, model=None, function=objective, **config):
        return generateOptimizer(model or ScalarModel(),
                                 {'optimizerType': 'Adam', 'lr': 0.05, 'eps': 0.1, **config},
                                 objective=function, graphingPolicy=plotter)

    def test_refresh_interval_does_not_drop_gradient_columns(self):
        plotter = AdamPlotter(update_every=5, display=False)
        optimizer = self.make(plotter)
        optimizer.train(12, showProgress=False)
        self.assertEqual(plotter.renderCount, 4)  # first, 5, 10, final 12
        self.assertEqual(plotter.gradientEpochs, list(range(1, 13)))
        self.assertEqual(tuple(plotter.gradientMatrix.shape), (1, 12))
        self.assertEqual(len(plotter.records), 12)

    def test_gradient_sampling_is_independent_of_refresh_and_final_flush(self):
        plotter = AdamPlotter(update_every=10, gradient_every=3, display=False)
        optimizer = self.make(plotter)
        optimizer.train(8, showProgress=False)
        self.assertEqual(plotter.gradientEpochs, [3, 6])
        self.assertEqual(plotter._last_render_epoch, 8)
        self.assertEqual(plotter.renderCount, 2)  # first and finish

    def test_repeated_train_and_direct_steps_continue_same_data(self):
        plotter = AdamPlotter(update_every=5, display=False)
        optimizer = self.make(plotter)
        optimizer.train(3, showProgress=False)
        figure = plotter.figure
        optimizer.train(4, showProgress=False)
        optimizer.step()
        plotter.finish(optimizer)
        self.assertIs(plotter.figure, figure)
        self.assertEqual(plotter.gradientEpochs, list(range(1, 9)))
        self.assertEqual([r['epoch'] for r in plotter.records], list(range(1, 9)))

    def test_zero_step_training_has_empty_data_and_valid_figure(self):
        plotter = AdamPlotter(display=False)
        optimizer = self.make(plotter)
        optimizer.train(0, showProgress=False)
        self.assertEqual(plotter.records, [])
        self.assertEqual(tuple(plotter.gradientMatrix.shape), (1, 0))
        self.assertIsNotNone(plotter.figure)
        optimizer.step()
        self.assertEqual(plotter._last_render_epoch, 1)
        self.assertEqual(plotter.gradientEpochs, [1])

    def test_signed_gradients_and_flattened_tensor_boundaries(self):
        model = ScalarModel(0.3)
        model.model = torch.nn.Linear(2, 2, dtype=torch.float64)
        model.params = list(model.model.parameters())
        model.parameterNames = ['layer.weight', 'layer.bias']
        function = lambda m: -m.model.weight.square().sum() + m.model.bias.sum()
        plotter = AdamPlotter(gradient_mode='signed', gradient_scale='linear', display=False)
        optimizer = self.make(plotter, model, function)
        # Compute the exact pre-update gradients independently.
        expected = torch.autograd.grad(function(model), model.getParams())
        optimizer.step()
        matrix = plotter.gradientMatrix
        torch.testing.assert_close(matrix[:, 0], torch.cat([g.reshape(-1) for g in expected]))
        self.assertEqual([(p['start'], p['stop']) for p in plotter.parameterInfo], [(0, 4), (4, 6)])
        labels = [label.get_text() for label in plotter.axes['gradient_heatmap'].get_yticklabels()]
        self.assertIn('layer.weight [0:4)', labels)
        self.assertIn('layer.bias [4:6)', labels)

    def test_none_gradients_are_nan_and_computed_zeros_remain_zero(self):
        model = ScalarModel()
        unused = torch.nn.Parameter(torch.tensor([2.0], dtype=torch.float64))
        model.params.append(unused)
        plotter = AdamPlotter(display=False)
        optimizer = self.make(plotter, model)
        optimizer.step()
        self.assertTrue(torch.isnan(plotter.gradientMatrix[1, 0]))
        zero_plotter = AdamPlotter(display=False)
        zero_optimizer = self.make(zero_plotter, function=lambda m: m.getState() * 0)
        zero_optimizer.step()
        self.assertEqual(zero_plotter.gradientMatrix.item(), 0)
        image = zero_plotter.axes['gradient_heatmap'].images[0].get_array()
        self.assertFalse(image.mask.any())

    def test_plotting_never_evaluates_the_objective(self):
        calls = []
        def function(model):
            calls.append(model)
            return objective(model)
        optimizer = self.make(AdamPlotter(update_every=1, display=False), function=function)
        optimizer.train(3, showProgress=False)
        self.assertEqual(len(calls), 6)  # Only Adam's before/after evaluations.

    def test_missing_p_is_required_only_for_p_panels(self):
        model = ScalarModel()
        del model.problemConfig['p']
        function = lambda m: -m.getState().square()
        optimizer = self.make(AdamPlotter(display=False), model, function)
        optimizer.step()
        self.assertIsNone(optimizer.history[0]['p'])
        optimizer.graphingPolicy = AdamPlotter(ci_vs_p=True, display=False)
        with self.assertRaises(ValueError):
            optimizer.train(1, showProgress=False)

    def test_complex_gradient_magnitude_and_signed_rejection(self):
        model = ScalarModel()
        model.model.weight = torch.nn.Parameter(torch.tensor([[0.3 + 0.2j]], dtype=torch.complex128))
        model.params = list(model.model.parameters())
        function = lambda m: -(m.getParams()[0] - (0.8 + 0.1j)).abs().square().sum()
        plotter = AdamPlotter(display=False)
        optimizer = self.make(plotter, model, function)
        optimizer.step()
        self.assertTrue(plotter.gradientMatrix.is_complex())
        self.assertTrue(torch.isfinite(plotter.gradientMatrix).all())
        optimizer.graphingPolicy = AdamPlotter(gradient_mode='signed', display=False)
        with self.assertRaises(ValueError):
            optimizer.train(1, showProgress=False)

    def test_monitoring_does_not_change_training_or_retain_graphs(self):
        observed = self.make(AdamPlotter(display=False), backprop_through_updates=True)
        plain = generateOptimizer(ScalarModel(), {'optimizerType': 'Adam', 'lr': 0.05,
                                                 'eps': 0.1, 'backprop_through_updates': True}, objective=objective)
        observed.train(3, showProgress=False)
        plain.train(3, showProgress=False)
        torch.testing.assert_close(observed.parameters[0], plain.parameters[0])
        self.assertEqual(observed.history, plain.history)
        gradient = observed.lastGradients[0]
        saved = observed.graphingPolicy.gradientMatrix.clone()
        self.assertFalse(saved.requires_grad)
        objective(observed.model).backward()
        self.assertIsNotNone(gradient.grad)
        observed.detachUpdateGraph()
        torch.testing.assert_close(observed.graphingPolicy.gradientMatrix, saved)

    def test_p_refresh_is_recorded_with_correct_old_and_new_ci(self):
        plotter = AdamPlotter(ci_vs_p=True, p_vs_epoch=True, display=False)
        optimizer = self.make(plotter)
        class Continuation:
            def afterStep(self, optimizer):
                optimizer.model.problemConfig['p'] = -0.5
                optimizer.refreshObjective()
        optimizer.continuationPolicy = Continuation()
        optimizer.train(1, showProgress=False)
        update, refresh = plotter.records
        self.assertEqual(update['p'], 0.8)
        self.assertEqual(update['objective_version'], 0)
        self.assertEqual(refresh['p'], -0.5)
        self.assertEqual(refresh['objective_version'], 1)
        self.assertAlmostEqual(refresh['objective'], objective(optimizer.model).item())
        self.assertEqual(update['epoch'], refresh['epoch'])
        self.assertEqual(len(plotter.gradientHistory), 1)
        _, best_values = plotter._series('epoch', 'best_objective', break_versions=True)
        self.assertTrue(any(value != value for value in best_values))

    def test_p_metadata_is_detached_and_captured_before_continuation(self):
        model = ScalarModel()
        model.problemConfig['p'] = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
        plotter = AdamPlotter(ci_vs_p=True, display=False)
        optimizer = self.make(plotter, model)
        optimizer.step()
        self.assertIsInstance(optimizer.history[0]['p'], float)
        model.problemConfig['p'] = torch.tensor(0.1, dtype=torch.float64)
        self.assertAlmostEqual(plotter.records[0]['p'], 0.8)

    def test_tuple_p_requires_component_and_selects_it(self):
        model = ScalarModel()
        model.problemConfig['p'] = (0.8, 0.1)
        function = lambda m: -(m.getState() - m.problemConfig['p'][0]).square()
        bad = AdamPlotter(ci_vs_p=True, display=False)
        optimizer = self.make(bad, model, function)
        with self.assertRaises(ValueError):
            optimizer.train(1, showProgress=False)
        self.assertEqual(optimizer.epoch, 0)
        good = AdamPlotter(ci_vs_p=True, p_component=1, display=False)
        optimizer = self.make(good, model, function)
        optimizer.step()
        xs, _ = good._series('p', 'objective')
        self.assertEqual(xs, [0.1, 0.1])

    def test_disabled_heatmap_has_no_gradient_copies(self):
        plotter = AdamPlotter(gradient_heatmap=False, display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        self.assertEqual(plotter.gradientHistory, [])
        self.assertEqual(set(plotter.axes), {'ci_vs_epoch'})

    def test_notebook_uses_one_display_handle(self):
        handle = MagicMock()
        with patch('IPython.get_ipython', return_value=object()), \
             patch('matplotlib.get_backend', return_value='module://matplotlib_inline.backend_inline'), \
             patch('IPython.display.display', return_value=handle) as display:
            plotter = AdamPlotter(update_every=2)
            optimizer = self.make(plotter)
            optimizer.train(5, showProgress=False)
            self.assertEqual(display.call_count, 1)
            self.assertEqual(handle.update.call_count, plotter.renderCount - 1)

    def test_new_optimizer_resets_monitor_data(self):
        plotter = AdamPlotter(display=False)
        first = self.make(plotter)
        first.train(3, showProgress=False)
        second = first.updateOptimConfig({'optimizerType': 'Adam'})
        second.train(1, showProgress=False)
        self.assertEqual(plotter.gradientEpochs, [1])
        self.assertEqual(len(plotter.records), 1)

    def test_failed_update_still_leaves_last_successful_frame(self):
        plotter = AdamPlotter(update_every=20, display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        optimizer.objective = lambda m: m.getState() * float('nan')
        with self.assertRaises(FloatingPointError):
            optimizer.train(2, showProgress=False)
        self.assertEqual(plotter.gradientEpochs, [1, 2])
        self.assertEqual(plotter._last_render_epoch, 2)

    def test_invalid_settings(self):
        cases = [dict(update_every=0), dict(update_every=True), dict(gradient_every=-1),
                 dict(gradient_mode='bad'), dict(gradient_scale='bad'), dict(p_component=-1),
                 dict(ci_vs_epoch=False, gradient_heatmap=False)]
        for config in cases:
            with self.subTest(config=config), self.assertRaises(ValueError):
                AdamPlotter(**config)
        with self.assertRaises(TypeError):
            AdamPlotter(gradient_heatmap='True')


if __name__ == '__main__':
    unittest.main()
