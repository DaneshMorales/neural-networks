"""Zero crossings, signed CI markers, observed p thresholds, and identical zoom data."""
import unittest

import matplotlib.pyplot as plt
from matplotlib.markers import MarkerStyle
import numpy as np
import torch

from optimizer import AdamPlotter, BeePlotter, NaivePolicy, PSOPlotter, generateOptimizer
from optimizer.continuation_plots import draw_ci_vs_p, draw_p_vs_epoch, highest_positive_p
from test_bee_optimizer import ToyModel


class ZeroZoomTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def monitor(self, kind, **options):
        settings = dict(ci_vs_p=True, p_vs_epoch=True, display=False)
        settings.update(options)
        if kind == 'Adam':
            return AdamPlotter(gradient_heatmap=False, **settings)
        if kind == 'PSO':
            return PSOPlotter(weight_bands=False, **settings)
        return BeePlotter(weight_bands=False, site_candles=False, **settings)

    def make(self, kind, monitor, *, fixed_weights=False):
        model, calls = ToyModel(), []
        model.problemConfig['p'] = .05

        def ci(m):
            calls.append(1)
            return m.getState()*0 + (.0505-m.problemConfig['p']) if fixed_weights else m.getState()-2*m.problemConfig['p']
        config = dict(optimizerType=kind)
        if kind == 'Adam':
            config['lr'] = .01
        elif kind == 'PSO':
            config.update(num_particles=3, init_spread=.1, seed=7)
        else:
            config.update(n_sites=3, n_elite_sites=1, n_foragers_site=2,
                          n_foragers_elite=3, n_scouts=1, init_spread=.1, seed=7)
        optimizer = generateOptimizer(model, config, objective=ci, graphingPolicy=monitor,
                                      continuationPolicy=NaivePolicy(every_epochs=2, p_step=.001))
        return optimizer, calls

    @staticmethod
    def records():
        return [dict(epoch=epoch, p=p, best_objective=ci, objective_version=version, event=event)
                for epoch, p, ci, version, event in [
                    (0, .05, -2e-6, 0, 'initial'), (1, .05, -1e-6, 0, 'update'),
                    (1, .051, -3e-6, 1, 'refresh'), (2, .051, 5e-7, 1, 'update'),
                    (2, .052, -1e-6, 2, 'refresh')]]

    def assert_x_marker(self, collection):
        marker = MarkerStyle('x')
        expected = marker.get_path().transformed(marker.get_transform())
        np.testing.assert_array_equal(collection.get_paths()[0].vertices, expected.vertices)

    def test_negative_best_markers_and_negative_latest_use_x(self):
        _, axis = plt.subplots()
        draw_ci_vs_p(axis, self.records())
        for label in ('Best CI < 0', '_before_p_change_negative', '_after_p_change_negative'):
            collection = next(c for c in axis.collections if c.get_label() == label)
            self.assert_x_marker(collection)
            self.assertTrue((collection.get_offsets()[:, 1] < 0).all())
        latest = next(c for c in axis.collections if c.get_label().startswith('Latest best'))
        self.assert_x_marker(latest)
        nonnegative = next(c for c in axis.collections if c.get_label() == '_best_ci_points')
        self.assertTrue((nonnegative.get_offsets()[:, 1] >= 0).all())

    def test_hollow_red_threshold_marks_observed_positive_ci_not_negative_final_p(self):
        records = self.records()
        _, axis = plt.subplots()
        draw_p_vs_epoch(axis, records)
        self.assertEqual(highest_positive_p(records), dict(epoch=2, p=.051, ci=5e-7))
        threshold = next(c for c in axis.collections if c.get_label() == 'Highest p with CI > 0')
        np.testing.assert_allclose(threshold.get_offsets(), [[2, .051]])
        self.assertEqual(threshold.get_facecolors().size, 0)
        np.testing.assert_allclose(threshold.get_edgecolors()[0, :3], [220/255, 38/255, 38/255])
        self.assertEqual(axis.lines[0].get_ydata()[-1], .052)

    def test_threshold_uses_highest_p_and_last_positive_tie_and_excludes_zero(self):
        records = [dict(epoch=0, p=.06, best_objective=0), dict(epoch=1, p=.058, best_objective=1e-6),
                   dict(epoch=2, p=.055, best_objective=1e-3), dict(epoch=3, p=.058, best_objective=1e-7)]
        self.assertEqual(highest_positive_p(records), dict(epoch=3, p=.058, ci=1e-7))
        for row in records:
            row['best_objective'] = 0
        self.assertIsNone(highest_positive_p(records))
        _, axis = plt.subplots()
        draw_p_vs_epoch(axis, records)
        self.assertFalse(any(c.get_label() == 'Highest p with CI > 0' for c in axis.collections))

    def test_zoom_shares_axes_and_matches_every_line_collection_and_population_sample(self):
        for kind in ('Adam', 'PSO', 'Bee'):
            with self.subTest(kind=kind):
                monitor = self.monitor(kind, zoomed_in=True, zoom_ci_limits=(-2e-6, 3e-6))
                optimizer, calls = self.make(kind, monitor)
                optimizer.train(4, showProgress=False)
                parent_names = ('ci_vs_epoch', 'ci_vs_p') if kind == 'Adam' else ('ci', 'ci_vs_p')
                for name in parent_names:
                    main, zoom = monitor.axes[name], monitor.axes[name+'_zoom']
                    self.assertTrue(main.get_shared_x_axes().joined(main, zoom))
                    self.assertEqual(main.get_xlim(), zoom.get_xlim())
                    self.assertEqual(zoom.get_ylim(), (-2e-6, 3e-6))
                    self.assertIsNone(zoom.get_legend())
                    for axis in (main, zoom):
                        zero = next(line for line in axis.lines if line.get_label() == '_ci_zero')
                        self.assertEqual(zero.get_alpha(), 1)
                        np.testing.assert_allclose(zero.get_ydata(), [0, 0])
                    self.assertEqual(len(main.lines), len(zoom.lines))
                    for original, copied in zip(main.lines, zoom.lines):
                        np.testing.assert_allclose(original.get_xdata(), copied.get_xdata(), equal_nan=True)
                        np.testing.assert_allclose(original.get_ydata(), copied.get_ydata(), equal_nan=True)
                    self.assertEqual(len(main.collections), len(zoom.collections))
                    for original, copied in zip(main.collections, zoom.collections):
                        self.assertEqual(type(original), type(copied))
                        np.testing.assert_allclose(original.get_offsets(), copied.get_offsets())
                        np.testing.assert_allclose(original.get_facecolors(), copied.get_facecolors())
                        if original.get_array() is not None:
                            np.testing.assert_allclose(original.get_array(), copied.get_array())
                count = len(calls)
                attached = self.monitor(kind, zoomed_in=True)
                attached.start(optimizer)
                self.assertEqual(len(calls), count)
                self.assertEqual(attached.pRecords, monitor.pRecords)

    def test_all_backends_mark_last_positive_threshold_after_p_becomes_negative(self):
        for kind in ('Adam', 'PSO', 'Bee'):
            with self.subTest(kind=kind):
                monitor = self.monitor(kind, zoomed_in=True)
                optimizer, _ = self.make(kind, monitor, fixed_weights=True)
                optimizer.train(4, showProgress=False)
                self.assertLess(optimizer.bestValue, 0)
                threshold = next(c for c in monitor.axes['p_vs_epoch'].collections
                                 if c.get_label() == 'Highest p with CI > 0')
                np.testing.assert_allclose(threshold.get_offsets(), [[2, .05]])
                latest = next(c for c in monitor.axes['ci_vs_p'].collections
                              if c.get_label().startswith('Latest best'))
                self.assert_x_marker(latest)

    def test_zoom_is_optional_and_does_not_force_disabled_ci_panels_on(self):
        for cls, options in ((AdamPlotter, dict(ci_vs_epoch=False, gradient_heatmap=False)),
                             (PSOPlotter, dict(ci_distribution=False, weight_bands=False)),
                             (BeePlotter, dict(ci_distribution=False, site_trajectories=False,
                                               weight_bands=False, site_candles=False))):
            with self.subTest(plotter=cls.__name__):
                monitor = cls(p_vs_epoch=True, zoomed_in=True, display=False, **options)
                kind = 'Adam' if cls is AdamPlotter else 'PSO' if cls is PSOPlotter else 'Bee'
                optimizer, _ = self.make(kind, monitor)
                optimizer.train(0, showProgress=False)
                self.assertEqual(set(monitor.axes), {'p_vs_epoch'})
                normal = self.monitor(kind)
                normal.start(optimizer)
                self.assertFalse(any(name.endswith('_zoom') for name in normal.axes))

    def test_invalid_zoom_configuration_fails_early_for_all_plotters(self):
        for cls in (AdamPlotter, PSOPlotter, BeePlotter):
            with self.subTest(plotter=cls.__name__), self.assertRaises(TypeError):
                cls(zoomed_in=1)
            for limits in ((1e-6, 2e-6), (0, 0), (-1, float('inf')), (-1, True), 'auto'):
                with self.subTest(plotter=cls.__name__, limits=limits), self.assertRaises((TypeError, ValueError)):
                    cls(zoom_ci_limits=limits)

    def test_bee_candle_panels_also_keep_an_opaque_zero_reference(self):
        monitor = BeePlotter(ci_distribution=False, site_trajectories=False, weight_bands=False,
                             display=False)
        optimizer, _ = self.make('Bee', monitor)
        optimizer.train(2, showProgress=False)
        for axis in monitor.axes['site_candles'].values():
            zero = next(line for line in axis.lines if line.get_label() == '_ci_zero')
            self.assertEqual(zero.get_alpha(), 1)
            self.assertLess(axis.get_ylim()[0], 0)
            self.assertGreater(axis.get_ylim()[1], 0)


if __name__ == '__main__':
    unittest.main()
