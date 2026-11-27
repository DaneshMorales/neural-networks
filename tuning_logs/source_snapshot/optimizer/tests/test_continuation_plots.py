"""Common p plots: exact score contexts, population samples, and retrospective history."""
import unittest

import matplotlib.pyplot as plt
import torch

from optimizer import AdamPlotter, BeePlotter, NaivePolicy, PSOPlotter, generateOptimizer
from test_bee_optimizer import ToyModel


class ContinuationPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def plotter(self, kind, **options):
        common = dict(ci_vs_p=True, p_vs_epoch=True, update_every=10, display=False)
        common.update(options)
        if kind == 'Adam':
            return AdamPlotter(ci_vs_epoch=False, gradient_heatmap=False, **common)
        if kind == 'PSO':
            return PSOPlotter(ci_distribution=False, weight_bands=False, **common)
        return BeePlotter(ci_distribution=False, site_trajectories=False, weight_bands=False,
                          site_candles=False, **common)

    def make(self, kind, monitor=None, *, policy=True, model=None):
        model = model or ToyModel()
        model.problemConfig['p'] = .05
        calls = []

        def ci(m):
            calls.append(1)
            return m.getState()-2*m.problemConfig['p']
        config = dict(optimizerType=kind)
        if kind == 'Adam':
            config['lr'] = .01
        elif kind == 'PSO':
            config.update(num_particles=3, init_spread=.1, seed=7)
        else:
            config.update(n_sites=3, n_elite_sites=1, n_foragers_site=2,
                          n_foragers_elite=3, n_scouts=1, init_spread=.1, seed=7)
        continuation = NaivePolicy(every_epochs=2, p_step=.001) if policy else None
        return generateOptimizer(model, config, objective=ci, continuationPolicy=continuation,
                                 graphingPolicy=monitor), calls

    def test_all_three_show_exact_before_after_scores_and_latest_best(self):
        for kind in ('Adam', 'PSO', 'Bee'):
            with self.subTest(kind=kind):
                monitor = self.plotter(kind)
                optimizer, calls = self.make(kind, monitor)
                optimizer.train(5, showProgress=False)
                self.assertEqual(set(monitor.axes), {'ci_vs_p', 'p_vs_epoch'})
                self.assertEqual(len(monitor.pRecords), 8)  # initial + 5 updates + 2 p changes
                refresh = [row for row in monitor.pRecords if row['event'] == 'refresh']
                self.assertEqual([row['epoch'] for row in refresh], [2, 4])
                axis = monitor.axes['ci_vs_p']
                before = next(c for c in axis.collections if c.get_label() == '_before_p_change')
                after = next(c for c in axis.collections if c.get_label() == 'After p change')
                for old, new, event in zip(before.get_offsets(), after.get_offsets(), optimizer.pHistory):
                    self.assertAlmostEqual(old[0], event['p_before'])
                    self.assertAlmostEqual(old[1], event['ci_before'])
                    self.assertAlmostEqual(new[0], event['p_after'])
                    self.assertAlmostEqual(new[1], event['ci_after'])
                fixed = next(c for c in axis.collections if c.get_label() == 'Best CI at fixed p')
                self.assertTrue(all(segment[0, 0] == segment[1, 0] for segment in fixed.get_segments()))
                star = next(c for c in axis.collections if c.get_label().startswith('Latest best'))
                self.assertAlmostEqual(star.get_offsets()[0, 0], optimizer.currentP)
                self.assertAlmostEqual(star.get_offsets()[0, 1], optimizer.bestValue)
                self.assertEqual(monitor.axes['p_vs_epoch'].lines[0].get_ydata()[-1], optimizer.currentP)
                self.assertEqual(monitor.renderCount, 2)
                count = len(calls)
                monitor.finish(optimizer)
                self.assertEqual(len(calls), count)

    def test_swarm_p_samples_keep_their_own_p_scores_and_bee_site_colors(self):
        for kind in ('PSO', 'Bee'):
            with self.subTest(kind=kind):
                monitor = self.plotter(kind)
                optimizer, _ = self.make(kind, monitor)
                optimizer.train(4, showProgress=False)
                scatter = next(c for c in monitor.axes['ci_vs_p'].collections
                               if c.get_label() == 'Population samples')
                key = 'particle_objectives' if kind == 'PSO' else 'candidate_objectives'
                values = torch.cat([row[key] for row in monitor.records])
                ps = torch.cat([torch.full_like(row[key], row['p']) for row in monitor.records])
                offsets = torch.from_numpy(scatter.get_offsets().data.copy())
                torch.testing.assert_close(offsets[:, 0], ps)
                torch.testing.assert_close(offsets[:, 1], values)
                if kind == 'Bee':
                    ids = torch.cat([row['candidate_site_ids'] for row in monitor.records])
                    expected = torch.tensor([monitor.siteColors[site] for site in ids.tolist()], dtype=torch.float64)
                    torch.testing.assert_close(torch.from_numpy(scatter.get_facecolors()[:, :3].copy()), expected)

    def test_late_attachment_recovers_all_saved_p_changes_without_evaluating(self):
        for kind in ('Adam', 'PSO', 'Bee'):
            with self.subTest(kind=kind):
                optimizer, calls = self.make(kind)
                optimizer.train(5, showProgress=False)
                count = len(calls)
                monitor = self.plotter(kind)
                monitor.start(optimizer)
                self.assertEqual(len(calls), count)
                refresh = [row for row in monitor.pRecords if row['event'] == 'refresh']
                self.assertEqual([row['epoch'] for row in refresh], [2, 4])
                for point, event in zip(refresh, optimizer.pHistory):
                    self.assertEqual(point['p'], event['p_after'])
                    self.assertEqual(point['best_objective'], event['ci_after'])

    def test_multiple_manual_changes_at_one_epoch_are_retained(self):
        for kind in ('Adam', 'PSO', 'Bee'):
            with self.subTest(kind=kind):
                optimizer, calls = self.make(kind, policy=False)
                optimizer.step()
                optimizer.updateP(.06)
                optimizer.updateP(.061)
                count = len(calls)
                monitor = self.plotter(kind)
                monitor.start(optimizer)
                changes = next(c for c in monitor.axes['ci_vs_p'].collections if c.get_label() == 'p change')
                self.assertEqual(len(changes.get_segments()), 2)
                self.assertEqual(len(calls), count)

    def test_zero_updates_fixed_p_and_new_optimizer_reset(self):
        for kind in ('Adam', 'PSO', 'Bee'):
            with self.subTest(kind=kind):
                monitor = self.plotter(kind)
                optimizer, _ = self.make(kind, monitor, policy=False)
                optimizer.train(0, showProgress=False)
                self.assertEqual(monitor.pRecords, [])
                optimizer.train(2, showProgress=False)
                self.assertEqual({row['p'] for row in monitor.pRecords}, {.05})
                self.assertFalse(any(c.get_label() == 'p change' for c in monitor.axes['ci_vs_p'].collections))
                fresh, _ = self.make(kind, monitor, policy=False)
                fresh.train(1, showProgress=False)
                self.assertEqual(len(monitor.pRecords), 2)

    def test_missing_p_and_tuple_component_are_validated_before_evaluation(self):
        for kind in ('Adam', 'PSO', 'Bee'):
            with self.subTest(kind=kind):
                monitor = self.plotter(kind)
                optimizer, calls = self.make(kind, monitor, policy=False)
                optimizer.model.problemConfig['p'] = None
                with self.assertRaises(ValueError):
                    optimizer.train(1, showProgress=False)
                self.assertEqual(calls, [])
                optimizer.model.problemConfig['p'] = (.05, .1)
                optimizer.objective = lambda m: m.getState()-m.problemConfig['p'][0]
                with self.assertRaises(ValueError):
                    optimizer.train(1, showProgress=False)
                monitor = self.plotter(kind, p_component=1)
                optimizer.graphingPolicy = monitor
                optimizer.train(1, showProgress=False)
                points = next(c for c in monitor.axes['ci_vs_p'].collections if c.get_label() == '_best_ci_points')
                self.assertTrue((points.get_offsets()[:, 0] == .1).all())

    def test_invalid_p_plot_options_are_rejected(self):
        for kind in ('Adam', 'PSO', 'Bee'):
            for options in (dict(ci_vs_p=1), dict(p_vs_epoch='yes')):
                with self.subTest(kind=kind, options=options), self.assertRaises(TypeError):
                    self.plotter(kind, **options)
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.plotter(kind, p_component=True)


if __name__ == '__main__':
    unittest.main()
