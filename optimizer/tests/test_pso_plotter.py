"""CI density accounting, variance geometry, parameter views, and display lifecycle."""
from copy import deepcopy
import importlib.util
import unittest
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import torch

from optimizer import generateOptimizer, PSOPlotter
from test_pso_optimizer import ToyModel, objective


class PSOPlotterTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def make(self, plotter, model=None, function=objective, **config):
        return generateOptimizer(model or ToyModel(),
                                 {'optimizerType': 'PSO', 'num_particles': 8, 'seed': 7,
                                  'init_spread': 0.1, **config},
                                 objective=function, graphingPolicy=plotter)

    def test_density_counts_every_particle_at_every_epoch_including_initial(self):
        plotter = PSOPlotter(update_every=20, display=False)
        optimizer = self.make(plotter)
        optimizer.train(3, showProgress=False)
        self.assertEqual(plotter.ciEpochs, [0, 1, 2, 3])
        self.assertEqual(plotter.ciDensity.shape, (4, 60))
        torch.testing.assert_close(plotter.ciDensity.sum(dim=1), torch.ones(4, dtype=torch.float64))
        for i, source in enumerate([optimizer.initialState, *optimizer.history]):
            expected = torch.histogram(source['particle_objectives'], bins=plotter.ciBinEdges).hist / 8
            torch.testing.assert_close(plotter.ciDensity[i], expected)
        self.assertEqual(plotter.renderCount, 2)  # first update and final state

    def test_refresh_interval_preserves_all_records(self):
        plotter = PSOPlotter(update_every=5, display=False)
        optimizer = self.make(plotter)
        optimizer.train(12, showProgress=False)
        self.assertEqual(plotter.renderCount, 4)
        self.assertEqual([row['epoch'] for row in plotter.records], list(range(13)))
        self.assertEqual(plotter._last_render_epoch, 12)

    def test_best_curve_and_trajectories_use_different_current_and_incumbent_values(self):
        plotter = PSOPlotter(particle_trajectories=True, display=False)
        optimizer = self.make(plotter, ToyModel(0.3, target=0.3), num_particles=1,
                              inertial_weight=1, cognitive_coefficient=0, social_coefficient=0)
        optimizer.pso.particles[0].velocity[0]['params'][0].fill_(1)
        optimizer.train(2, showProgress=False)
        self.assertGreater(float(plotter.ciBinEdges[-1]), 0)
        torch.testing.assert_close(plotter.ciDensity.sum(dim=1), torch.ones(3, dtype=torch.float64))
        lines = plotter.axes['ci'].get_lines()
        current = torch.as_tensor(lines[0].get_ydata())
        best = torch.as_tensor(next(line for line in lines if line.get_label() == 'Best CI').get_ydata())
        torch.testing.assert_close(current, torch.tensor([0., -1., -4.], dtype=torch.float64))
        torch.testing.assert_close(best, torch.zeros(3, dtype=torch.float64))

    def test_explicit_ci_zoom_does_not_renormalize_visible_subset(self):
        plotter = PSOPlotter(ci_limits=(-0.001, 0), display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        self.assertTrue((plotter.ciDensity.sum(dim=1) < 1).all())
        self.assertEqual(plotter.records[0]['particle_objectives'].numel(), 8)
        self.assertEqual(plotter.axes['ci'].get_ylim(), (-0.001, 0))

    def test_weight_color_and_band_thickness_match_recorded_mean_and_variance(self):
        plotter = PSOPlotter(weight_limits=(-1, 1), variance_limit=0.01, display=False)
        optimizer = self.make(plotter, ToyModel(width=2))
        optimizer.train(2, showProgress=False)
        rows = [optimizer.initialState, *optimizer.history]
        means = torch.stack([row['parameter_mean'] for row in rows])
        variances = torch.stack([row['parameter_variance'] for row in rows])
        for index, collection in enumerate(plotter.axes['weight_bands'].collections):
            torch.testing.assert_close(torch.from_numpy(collection.get_array().data.copy()), means[:, index])
            for epoch, polygon in enumerate(collection.get_paths()):
                observed_width = polygon.vertices[:, 1].max() - polygon.vertices[:, 1].min()
                expected_width = 0.08 + 0.8 * min(float(variances[epoch, index]) / 0.01, 1)
                self.assertAlmostEqual(observed_width, expected_width)
        self.assertEqual(plotter.weightLimits, (-1, 1))
        labels = [label.get_text() for label in plotter.axes['weight_bands'].get_yticklabels()]
        self.assertEqual(labels, ['0 · weight [0]', '1 · weight [1]', '2 · bias [0]'])
        ci_box = plotter.axes['ci'].get_position()
        weight_box = plotter.axes['weight_bands'].get_position()
        self.assertAlmostEqual(ci_box.x0, weight_box.x0)
        self.assertAlmostEqual(ci_box.x1, weight_box.x1)

    def test_variance_cap_limits_width_without_changing_raw_data(self):
        plotter = PSOPlotter(variance_limit=1e-12, display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        polygon = plotter.axes['weight_bands'].collections[0].get_paths()[0]
        self.assertAlmostEqual(polygon.vertices[:, 1].ptp(), 0.88)
        self.assertGreater(float(plotter.records[0]['parameter_variance'][0]), 1e-12)

    def test_zero_variance_stays_visible_and_uses_valid_ci_range(self):
        plotter = PSOPlotter(display=False)
        optimizer = self.make(plotter, init_spread=0, function=lambda m: 0.0)
        optimizer.step()
        self.assertEqual(plotter.varianceLimit, 0)
        self.assertLess(float(plotter.ciBinEdges[0]), 0)
        self.assertGreater(float(plotter.ciBinEdges[-1]), 0)
        polygon = plotter.axes['weight_bands'].collections[0].get_paths()[0]
        self.assertAlmostEqual(polygon.vertices[:, 1].ptp(), 0.08)

    def test_parameter_paging_and_tensor_global_range_selection(self):
        plotter = PSOPlotter(parameters_per_page=16, best_weight_background=True, display=False)
        optimizer = self.make(plotter, ToyModel(width=80))
        optimizer.step()
        self.assertEqual(plotter.pageCount, 6)
        self.assertEqual(plotter.visibleParameters, list(range(16)))
        before, figure, axes_count = optimizer.epoch, plotter.figure, len(plotter.figure.axes)
        scales = plotter.weightLimits, plotter.varianceLimit
        plotter.setParameterPage(5)
        self.assertEqual(plotter.visibleParameters, [80])
        self.assertEqual((plotter.weightLimits, plotter.varianceLimit), scales)
        self.assertEqual(optimizer.epoch, before)
        self.assertIs(plotter.figure, figure)
        self.assertEqual(len(plotter.figure.axes), axes_count)
        plotter.selectParameters(tensor='weight', parameter_range=(10, 30), page=1)
        self.assertEqual(plotter.visibleParameters, list(range(26, 30)))
        plotter.selectParameters(tensor='bias')
        self.assertEqual(plotter.visibleParameters, [80])
        self.assertEqual(plotter.pageCount, 1)

    def test_invalid_view_leaves_previous_selection_unchanged(self):
        plotter = PSOPlotter(display=False)
        optimizer = self.make(plotter, ToyModel(width=2))
        optimizer.step()
        visible, renders = plotter.visibleParameters[:], plotter.renderCount
        for settings in [dict(page=1), dict(tensor='missing'), dict(parameter_range=(0, 10)),
                         dict(tensor='bias', parameter_range=(0, 2))]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                plotter.selectParameters(**settings)
            self.assertEqual(plotter.visibleParameters, visible)
            self.assertEqual(plotter.renderCount, renders)

    @unittest.skipUnless(importlib.util.find_spec('qucumber'), 'QuCumber is not installed')
    def test_none_displays_all_rbm_weights_and_biases_on_one_page(self):
        from models.nn_state import Model
        model = Model(dict(m=1, n=3, encoding='d-ary', modelType='RBM', modelSpec={'nh': 12}))
        plotter = PSOPlotter(parameters_per_page=None, best_weight_background=True, display=False)
        self.assertEqual(plotter.pageCount, 0)
        function = lambda m: -sum(p.square().sum() for p in m.getParams())
        optimizer = self.make(plotter, model, function=function)
        optimizer.step()
        self.assertEqual(plotter.pageCount, 1)
        self.assertEqual(plotter.visibleParameters, list(range(model.num_parameters)))
        self.assertEqual(len(plotter.axes['weight_bands'].collections), model.num_parameters)
        self.assertEqual(plotter.axes['weight_bands'].images[0].get_array().shape,
                         (model.num_parameters, 2))
        labels = [label.get_text() for label in plotter.axes['weight_bands'].get_yticklabels()]
        for info in optimizer.parameterInfo:
            if 'bias' in info['name']:
                for index in range(info['start'], info['stop']):
                    self.assertIn(f"{index} · {info['name']} [{index - info['start']}]", labels)

    def test_none_preserves_filters_and_rejects_nonzero_pages(self):
        plotter = PSOPlotter(parameters_per_page=None, parameter_tensor='weight',
                             parameter_range=(10, 30), display=False)
        optimizer = self.make(plotter, ToyModel(width=40))
        optimizer.step()
        self.assertEqual(plotter.visibleParameters, list(range(10, 30)))
        self.assertEqual(plotter.pageCount, 1)
        with self.assertRaises(ValueError):
            plotter.setParameterPage(1)
        self.assertEqual(plotter.visibleParameters, list(range(10, 30)))
        plotter.selectParameters()
        self.assertEqual(plotter.visibleParameters, list(range(41)))
        self.assertEqual(plotter.pageCount, 1)
        with self.assertRaises(ValueError):
            PSOPlotter(parameters_per_page=None, parameter_page=1)
        with self.assertRaises(ValueError):
            PSOPlotter(parameters_per_page=None).setParameterPage(1)

    def test_invalid_model_dependent_filters_fail_before_training(self):
        for settings in [dict(parameter_page=1), dict(parameter_tensor='missing'),
                         dict(parameter_range=(0, 20))]:
            plotter = PSOPlotter(display=False, **settings)
            optimizer = self.make(plotter, function=lambda m: self.fail('Must validate first.'))
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                optimizer.train(1, showProgress=False)
            self.assertEqual(optimizer.epoch, 0)

    def test_no_extra_ci_evaluations_during_redraws_or_parameter_selection(self):
        calls = []
        plotter = PSOPlotter(update_every=1, best_weight_background=True, display=False)
        optimizer = self.make(plotter, ToyModel(width=2),
                              function=lambda m: (calls.append(1), objective(m))[1])
        optimizer.train(3, showProgress=False)
        self.assertEqual(len(calls), 32)
        plotter.selectParameters(tensor='bias')
        plotter.selectParameters(parameter_range=(0, 1))
        plotter.setParameterPage(0)
        self.assertEqual(len(calls), 32)

    def test_plot_records_are_independent_detached_cpu_snapshots(self):
        plotter = PSOPlotter(best_weight_background=True, display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        history = deepcopy(optimizer.history[0])
        for value in plotter.records[-1].values():
            if isinstance(value, torch.Tensor):
                self.assertEqual(value.device.type, 'cpu')
                self.assertFalse(value.requires_grad)
                self.assertIsNone(value.grad_fn)
        plotter.records[-1]['particle_objectives'].add_(100)
        plotter.records[-1]['best_position'].add_(100)
        torch.testing.assert_close(optimizer.history[0]['particle_objectives'], history['particle_objectives'])
        torch.testing.assert_close(optimizer.history[0]['best_position'], history['best_position'])

    def test_background_uses_historical_incumbent_weights_not_current_particles(self):
        plotter = PSOPlotter(best_weight_background=True, display=False)
        optimizer = self.make(plotter, ToyModel(0.3, target=0.3), num_particles=1,
                              inertial_weight=1, cognitive_coefficient=0, social_coefficient=0)
        optimizer.pso.particles[0].velocity[0]['params'][0].fill_(1)
        optimizer.train(2, showProgress=False)
        image = plotter.axes['weight_bands'].images[0]
        torch.testing.assert_close(torch.from_numpy(image.get_array().data.copy()),
                                   torch.full((1, 3), 0.3, dtype=torch.float64))
        mean_band = plotter.axes['weight_bands'].collections[0]
        torch.testing.assert_close(torch.from_numpy(mean_band.get_array().data.copy()),
                                   torch.tensor([0.3, 1.3, 2.3], dtype=torch.float64))

    def test_background_and_mean_share_color_scale_including_best_extremes(self):
        plotter = PSOPlotter(best_weight_background=True, display=False)
        optimizer = self.make(plotter, max_velocity=0)
        optimizer.step()
        mean_limit = max(float(row['parameter_mean'].abs().max()) for row in plotter.records)
        best_limit = max(float(row['best_position'].abs().max()) for row in plotter.records)
        self.assertGreater(best_limit, mean_limit)
        self.assertEqual(plotter.weightLimits, (-best_limit, best_limit))
        axis = plotter.axes['weight_bands']
        self.assertIs(axis.images[0].norm, axis.collections[0].norm)
        fixed = PSOPlotter(best_weight_background=True, weight_limits=(-1, 1), display=False)
        fixed.start(optimizer)
        self.assertEqual(fixed.weightLimits, (-1, 1))
        self.assertIs(fixed.axes['weight_bands'].images[0].norm,
                      fixed.axes['weight_bands'].collections[0].norm)

    def test_background_toggle_off_keeps_plain_view_and_skips_best_weight_copies(self):
        plotter = PSOPlotter(best_weight_background=False, display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        self.assertEqual(len(plotter.axes['weight_bands'].images), 0)
        self.assertNotIn('best_position', plotter.records[-1])

    def test_background_can_attach_to_existing_history_without_evaluating_ci(self):
        calls = []
        optimizer = self.make(None, ToyModel(width=2),
                              function=lambda m: (calls.append(1), objective(m))[1])
        optimizer.train(3, showProgress=False)
        count = len(calls)
        plotter = PSOPlotter(best_weight_background=True, display=False)
        plotter.start(optimizer)
        plotter.selectParameters(tensor='bias')
        self.assertEqual(len(calls), count)
        self.assertEqual(optimizer.epoch, 3)
        expected = torch.stack([row['best_position'] for row in [optimizer.initialState, *optimizer.history]])
        image = plotter.axes['weight_bands'].images[0]
        torch.testing.assert_close(torch.from_numpy(image.get_array().data.copy()), expected[:, 2:].T)

    def test_p_refresh_uses_latest_density_and_breaks_best_curve(self):
        plotter = PSOPlotter(particle_trajectories=True, best_weight_background=True, display=False)
        optimizer = self.make(plotter)
        class Continuation:
            def afterStep(self, optimizer):
                if optimizer.epoch == 2:
                    optimizer.model.problemConfig['p'] = -0.5
                    optimizer.refreshObjective()
        optimizer.continuationPolicy = Continuation()
        optimizer.train(3, showProgress=False)
        update, refresh = plotter.records[2:4]
        self.assertEqual((update['epoch'], refresh['epoch']), (2, 2))
        self.assertEqual((update['p'], refresh['p']), (0.8, -0.5))
        expected = torch.histogram(refresh['particle_objectives'], bins=plotter.ciBinEdges).hist / 8
        torch.testing.assert_close(plotter.ciDensity[2], expected)
        line = next(line for line in plotter.axes['ci'].lines if line.get_label() == 'Best CI')
        self.assertTrue(torch.isnan(torch.as_tensor(line.get_ydata())).any())
        torch.testing.assert_close(update['parameter_mean'], refresh['parameter_mean'])
        image = plotter.axes['weight_bands'].images[0]
        torch.testing.assert_close(torch.from_numpy(image.get_array().data[:, 2].copy()),
                                   optimizer.refreshHistory[0]['best_position'])

    def test_attach_after_training_collects_all_existing_history(self):
        optimizer = self.make(None)
        optimizer.train(3, showProgress=False)
        plotter = PSOPlotter(display=False)
        plotter.start(optimizer)
        self.assertEqual([row['epoch'] for row in plotter.records], [0, 1, 2, 3])
        self.assertEqual(plotter.ciEpochs, [0, 1, 2, 3])

    def test_monitoring_does_not_change_swarm_or_torch_random_stream(self):
        model_a, model_b = ToyModel(), ToyModel()
        plotter = PSOPlotter(display=False)
        a, b = self.make(plotter, model_a), self.make(None, model_b)
        rng = torch.get_rng_state().clone()
        a.train(3, showProgress=False)
        b.train(3, showProgress=False)
        torch.testing.assert_close(a.positions, b.positions)
        torch.testing.assert_close(a.velocities, b.velocities)
        torch.testing.assert_close(a.personalBestPositions, b.personalBestPositions)
        self.assertEqual(a.bestValue, b.bestValue)
        torch.testing.assert_close(torch.get_rng_state(), rng)

    def test_repeated_training_and_direct_steps_reuse_figure_and_history(self):
        plotter = PSOPlotter(display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        figure = plotter.figure
        optimizer.train(2, showProgress=False)
        optimizer.step()
        plotter.finish(optimizer)
        self.assertIs(plotter.figure, figure)
        self.assertEqual([row['epoch'] for row in plotter.records], list(range(6)))

    def test_zero_step_training_then_first_update(self):
        plotter = PSOPlotter(display=False)
        optimizer = self.make(plotter)
        optimizer.train(0, showProgress=False)
        self.assertEqual(plotter.records, [])
        self.assertEqual(tuple(plotter.ciDensity.shape), (0, 60))
        optimizer.step()
        self.assertEqual(plotter._last_render_epoch, 1)
        self.assertEqual(len(plotter.records), 2)

    def test_one_notebook_display_handle_including_page_changes(self):
        handle = MagicMock()
        with patch('IPython.get_ipython', return_value=object()), \
             patch('matplotlib.get_backend', return_value='module://matplotlib_inline.backend_inline'), \
             patch('IPython.display.display', return_value=handle) as display:
            plotter = PSOPlotter(update_every=2)
            optimizer = self.make(plotter)
            optimizer.train(3, showProgress=False)
            plotter.setParameterPage(0)
            self.assertEqual(display.call_count, 1)
            self.assertEqual(handle.update.call_count, plotter.renderCount - 1)

    def test_new_optimizer_resets_plot_data(self):
        plotter = PSOPlotter(display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        replacement = optimizer.updateOptimConfig({'optimizerType': 'PSO', 'num_particles': 3, 'seed': 2})
        replacement.train(1, showProgress=False)
        self.assertEqual([row['epoch'] for row in plotter.records], [0, 1])
        self.assertEqual(plotter.records[0]['particle_objectives'].numel(), 3)

    def test_failed_update_preserves_last_successful_frame(self):
        plotter = PSOPlotter(update_every=20, display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        records, renders = len(plotter.records), plotter.renderCount
        optimizer.objective = lambda m: float('nan')
        with self.assertRaises(FloatingPointError):
            optimizer.train(1, showProgress=False)
        self.assertEqual((len(plotter.records), plotter.renderCount), (records, renders))

    def test_panel_toggles_and_no_weight_copies_when_disabled(self):
        plotter = PSOPlotter(weight_bands=False, best_weight_background=True, display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        self.assertEqual(set(plotter.axes), {'ci'})
        self.assertNotIn('parameter_mean', plotter.records[-1])
        self.assertNotIn('best_position', plotter.records[-1])
        plotter = PSOPlotter(ci_distribution=False, display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        self.assertEqual(set(plotter.axes), {'weight_bands'})

    def test_wrong_backend_and_invalid_settings(self):
        for settings in [dict(update_every=0), dict(update_every=True), dict(ci_bins=1),
                         dict(parameters_per_page=0), dict(parameters_per_page=True),
                         dict(parameters_per_page=-1), dict(parameters_per_page=2.5),
                         dict(parameter_page=-1),
                         dict(parameter_range=(2, 1)), dict(ci_limits=(1, 1)),
                         dict(weight_limits=(0, float('inf'))), dict(variance_limit=0),
                         dict(ci_distribution=False, weight_bands=False)]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                PSOPlotter(**settings)
        for settings in [dict(weight_bands='True'), dict(best_weight_background='True'),
                         dict(best_weight_background=1), dict(display=1), dict(parameter_tensor=3),
                         dict(ci_limits='auto'), dict(variance_limit=True), dict(parameter_range=2)]:
            with self.subTest(settings=settings), self.assertRaises(TypeError):
                PSOPlotter(**settings)
        plotter = PSOPlotter(display=False)
        optimizer = generateOptimizer(ToyModel(), {'optimizerType': 'Adam'}, objective=objective,
                                      graphingPolicy=plotter)
        with self.assertRaises(TypeError):
            optimizer.train(1, showProgress=False)
        self.assertEqual(optimizer.epoch, 0)


if __name__ == '__main__':
    unittest.main()
