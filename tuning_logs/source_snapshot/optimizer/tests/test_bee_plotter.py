"""Whole-population accounting, historical weights, site identity, and CI candles."""
from copy import deepcopy
import importlib.util
import unittest
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import torch

from optimizer import BeePlotter, generateOptimizer
from test_bee_optimizer import ToyModel, objective


class BeePlotterTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def make(self, plotter=None, model=None, function=objective, **config):
        settings = dict(optimizerType='Bee', n_sites=3, n_elite_sites=1,
                        n_foragers_site=2, n_foragers_elite=4, n_scouts=2,
                        init_spread=.1, initial_ngh=.01, seed=7)
        settings.update(config)
        return generateOptimizer(model or ToyModel(), settings, objective=function, graphingPolicy=plotter)

    def test_distance_matrix_uses_all_parameters_and_stable_lineage_order(self):
        plotter = BeePlotter(site_distances=True, parameter_tensor='weight', parameters_per_page=1,
                             weight_bands=False, site_candles=False, display=False)
        optimizer = self.make(plotter, ToyModel(width=2))
        optimizer.train(3, showProgress=False)
        self.assertEqual(len(plotter.records), 4)
        for point, raw in zip(plotter.records, [optimizer.initialState, *optimizer.history]):
            positions = raw['positions'].double()
            expected = (positions[:, None, :] - positions[None, :, :]).square().mean(dim=-1).sqrt()
            torch.testing.assert_close(point['site_distances'], expected)
            self.assertFalse(point['site_distances'].requires_grad)
        row = optimizer.history[-1]
        order = [row['site_ids'].tolist().index(site) for site in plotter.distanceSiteIds]
        expected = plotter.records[-1]['site_distances'][order][:, order]
        torch.testing.assert_close(plotter.siteDistances, expected)
        torch.testing.assert_close(plotter.siteDistances, plotter.siteDistances.T)
        self.assertTrue((plotter.siteDistances.diag() == 0).all())
        self.assertEqual([plotter.siteToLineage[site] for site in plotter.distanceSiteIds], [0, 1, 2])
        # Paging the weight display must not change geometry or omit its biases.
        filtered = row['positions'][:, :2]
        weights_only = (filtered[:, None, :] - filtered[None, :, :]).square().mean(dim=-1).sqrt()
        self.assertFalse(torch.allclose(plotter.records[-1]['site_distances'], weights_only))
        axis = plotter.axes['site_distances']
        self.assertEqual([tick.get_text() for tick in axis.get_xticklabels()],
                         [f'Site {site}' for site in plotter.distanceSiteIds])
        for tick, site in zip(axis.get_yticklabels(), plotter.distanceSiteIds):
            self.assertEqual(tick.get_color(), plotter.siteColors[site])
        limit = max(float(point['site_distances'].max()) for point in plotter.records)
        self.assertEqual(axis.images[0].get_clim(), (0, limit))

    def test_radius_history_keeps_retired_sites_and_restart_markers(self):
        plotter = BeePlotter(ci_distribution=False, site_trajectories=False, weight_bands=False,
                             site_candles=False, site_distances=True, site_radii=True,
                             update_every=10, display=False)
        optimizer = self.make(plotter, function=lambda m: 1.0, n_sites=1, n_elite_sites=0,
                              n_scouts=0, stagnation_limit=2, shrink_factor=.5)
        optimizer.train(8, showProgress=False)
        self.assertEqual(set(plotter.axes), {'site_distances', 'site_radii'})
        self.assertEqual(set(plotter.radiusData), {0, 1, 2})
        for point, raw in zip(plotter.records, [optimizer.initialState, *optimizer.history]):
            torch.testing.assert_close(point['neighborhood_radii'], raw['neighborhood_radii'])
            for site, radius in zip(raw['site_ids'].tolist(), raw['neighborhood_radii'].tolist()):
                samples = [sample for sample in plotter.radiusData[site] if sample['epoch'] == raw['epoch']]
                self.assertEqual(samples[0]['radius'], radius)
        axis = plotter.axes['site_radii']
        self.assertEqual(axis.get_yscale(), 'log')
        restarts = next(c for c in axis.collections if c.get_label() == 'Restart')
        self.assertEqual(list(restarts.get_offsets()[:, 0]), [3, 6])
        for site, points in plotter.radiusData.items():
            line = next(line for line in axis.lines if line.get_color() == plotter.siteColors[site])
            self.assertEqual(list(line.get_xdata()), [point['epoch'] for point in points])
            self.assertEqual(list(line.get_ydata()), [point['radius'] for point in points])
        self.assertEqual(plotter.renderCount, 2)

    def test_geometry_attaches_to_existing_history_and_handles_objective_refresh(self):
        calls = []
        optimizer = self.make(function=lambda m: (calls.append(1), objective(m))[1])
        optimizer.train(3, showProgress=False)
        optimizer.model.problemConfig['p'] = -.5
        optimizer.refreshObjective()
        before = len(calls)
        plotter = BeePlotter(site_distances=True, site_radii=True, display=False)
        plotter.start(optimizer)
        self.assertEqual(len(calls), before)
        self.assertEqual(plotter.records[-1]['event'], 'refresh')
        self.assertEqual(plotter.records[-1]['objective_version'], 1)
        self.assertEqual(sum(len(points) for points in plotter.radiusData.values()), len(plotter.records)*3)
        plotter.records[-1]['neighborhood_radii'].zero_()
        self.assertTrue((optimizer.refreshHistory[-1]['neighborhood_radii'] > 0).all())

    def test_geometry_does_not_change_optimizer_evaluations_or_random_search(self):
        config = dict(n_scouts=1, stagnation_limit=1)
        plain = self.make(function=lambda m: 1.0, **config)
        plotter = BeePlotter(site_distances=True, site_radii=True, display=False)
        monitored = self.make(plotter, function=lambda m: 1.0, **config)
        plain.train(3, showProgress=False)
        monitored.train(3, showProgress=False)
        self.assertEqual(monitored.totalEvaluations, plain.totalEvaluations)
        torch.testing.assert_close(monitored.positions, plain.positions, rtol=0, atol=0)
        torch.testing.assert_close(monitored.siteIds, plain.siteIds, rtol=0, atol=0)

    def test_zero_radii_and_single_site_have_valid_geometry_scales(self):
        plotter = BeePlotter(ci_distribution=False, site_trajectories=False, weight_bands=False,
                             site_candles=False, site_distances=True, site_radii=True, display=False)
        optimizer = self.make(plotter, n_sites=1, n_elite_sites=0, n_scouts=0, initial_ngh=0)
        optimizer.step()
        self.assertEqual(plotter.siteDistances.tolist(), [[0.]])
        self.assertEqual(plotter.axes['site_distances'].images[0].get_clim(), (0, 1))
        self.assertEqual(plotter.axes['site_radii'].get_yscale(), 'linear')
        self.assertEqual(plotter.radiusData[0][-1]['radius'], 0)

    def test_geometry_toggles_are_independent_and_skip_unused_data(self):
        for distances, radii in ((True, False), (False, True), (False, False)):
            plotter = BeePlotter(site_distances=distances, site_radii=radii, display=False)
            optimizer = self.make(plotter)
            optimizer.step()
            self.assertEqual('site_distances' in plotter.axes, distances)
            self.assertEqual('site_radii' in plotter.axes, radii)
            self.assertEqual('site_distances' in plotter.records[-1], distances)
            self.assertEqual('neighborhood_radii' in plotter.records[-1], radii)

    def test_every_candidate_marker_matches_its_recorded_site_color(self):
        plotter = BeePlotter(weight_bands=False, site_candles=False, display=False)
        optimizer = self.make(plotter, stagnation_limit=1, function=lambda m: 1.0)
        optimizer.train(3, showProgress=False)
        rows = [optimizer.initialState, *optimizer.history]
        scatter = next(c for c in plotter.axes['ci'].collections if c.get_label() == '_candidate_points')
        expected_ids = torch.cat([row['evaluations']['site_ids'] for row in rows])
        expected_scores = torch.cat([row['evaluations']['objectives'] for row in rows])
        expected_epochs = torch.cat(
            [torch.full_like(row['evaluations']['objectives'], row['epoch']) for row in rows])
        offsets = torch.from_numpy(scatter.get_offsets().data.copy())
        torch.testing.assert_close(offsets[:, 0], expected_epochs)
        torch.testing.assert_close(offsets[:, 1], expected_scores)
        facecolors = torch.from_numpy(scatter.get_facecolors().copy())
        expected_colors = torch.tensor([plotter.siteColors[int(site)]
                                       for site in expected_ids], dtype=torch.float64)
        torch.testing.assert_close(facecolors[:, :3], expected_colors)
        self.assertTrue((facecolors[:, 3] == .55).all())
        self.assertFalse(plotter._colorbar_axes['ci'].get_visible())
        self.assertIn('restart', optimizer.history[1]['evaluations']['kinds'])
        self.assertIn('scout', optimizer.history[1]['evaluations']['kinds'])
        for raw, point in zip(rows, plotter.records):
            torch.testing.assert_close(point['candidate_site_ids'], raw['evaluations']['site_ids'])

    def test_point_identity_survives_objective_refresh_and_cached_initial_state(self):
        optimizer = self.make()
        optimizer.refreshObjective()
        optimizer.train(2, showProgress=False)
        optimizer.model.problemConfig['p'] = -.5
        optimizer.refreshObjective()
        calls = optimizer.totalEvaluations
        plotter = BeePlotter(weight_bands=False, site_candles=False, display=False)
        plotter.start(optimizer)
        latest = plotter._latest_rows()
        scatter = next(c for c in plotter.axes['ci'].collections if c.get_label() == '_candidate_points')
        self.assertEqual(optimizer.totalEvaluations, calls)
        self.assertEqual(latest[0]['candidate_site_ids'].numel(), 3)
        raw = optimizer.refreshHistory[-1]['evaluations']
        mask = torch.tensor([kind != 'incumbent' for kind in raw['kinds']])
        torch.testing.assert_close(latest[-1]['candidate_site_ids'], raw['site_ids'][mask])
        expected_ids = torch.cat([row['candidate_site_ids'] for row in latest])
        colors = torch.tensor([plotter.siteColors[int(site)] for site in expected_ids], dtype=torch.float64)
        torch.testing.assert_close(torch.from_numpy(scatter.get_facecolors()[:, :3].copy()), colors)

    def test_density_style_remains_available_and_point_legend_works_without_site_curves(self):
        plotter = BeePlotter(ci_style='density', weight_bands=False, site_candles=False, display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        self.assertTrue(plotter._colorbar_axes['ci'].get_visible())
        self.assertFalse(any(c.get_label() == '_candidate_points' for c in plotter.axes['ci'].collections))
        torch.testing.assert_close(plotter.ciDensity.sum(dim=1), torch.ones(3, dtype=torch.float64))
        points = BeePlotter(site_trajectories=False, weight_bands=False, site_candles=False, display=False)
        points.start(optimizer)
        labels = points.axes['ci'].get_legend_handles_labels()[1]
        for site in optimizer.siteIds.tolist():
            self.assertIn(f'Site {site}', labels)
        with self.assertRaises(ValueError):
            BeePlotter(ci_style='unknown')
        with self.assertRaises(TypeError):
            BeePlotter(ci_style=True)

    def test_lineage_keeps_initial_and_restarted_sites_in_one_panel(self):
        plotter = BeePlotter(candle_every=1, display=False)
        optimizer = self.make(plotter, function=lambda m: 1.0, n_sites=1, n_elite_sites=0,
                              n_foragers_site=2, n_scouts=0, stagnation_limit=2)
        optimizer.train(8, showProgress=False)
        self.assertEqual(plotter.visibleSites, [0])
        self.assertEqual(optimizer.siteIds.tolist(), [2])
        self.assertEqual(plotter.siteLineages, {0: [0, 1, 2]})
        self.assertEqual([e['epoch'] for e in plotter.lineageEvents], [3, 6])
        self.assertTrue(all(e['kind'] == 'restart' for e in plotter.lineageEvents))
        artists = plotter.candleArtists[0]
        self.assertEqual(artists['epochs'], [1, 2, 4, 5, 7, 8])
        self.assertEqual(artists['site_ids'], [0, 0, 1, 1, 2, 2])
        for site_id, box in zip(artists['site_ids'], artists['boxes']):
            self.assertEqual(tuple(box.get_facecolor()[:3]), plotter.siteColors[site_id])
        axis = plotter.axes['site_candles'][0]
        restarts = next(c for c in axis.collections if c.get_label() == '_lineage_restart')
        self.assertEqual(list(restarts.get_offsets()[:, 0]), [3, 6])
        main_restarts = next(c for c in plotter.axes['ci'].collections if c.get_label() == 'Restart')
        self.assertEqual(list(main_restarts.get_offsets()[:, 0]), [3, 6])
        centers = [line for line in axis.lines if line.get_linestyle() == '--']
        self.assertTrue(any(0 in line.get_xdata() for line in centers))

    def test_first_update_preserves_foragers_from_initial_site_displaced_by_scout(self):
        plotter = BeePlotter(update_every=1, candle_every=1, display=False)
        optimizer = self.make(plotter, n_sites=1, n_elite_sites=0, n_foragers_site=1,
                              n_scouts=1, initial_ngh=0, min_param_value=-1, max_param_value=1)
        with patch.object(optimizer, '_random', side_effect=[torch.tensor([[.5]], dtype=torch.float64),
                                                             torch.tensor([[.9]], dtype=torch.float64)]):
            optimizer.step()
        self.assertEqual(optimizer.siteIds.tolist(), [1])
        self.assertEqual(plotter.visibleSites, [0])
        self.assertEqual(plotter.candleArtists[0]['site_ids'], [0])
        self.assertEqual(plotter.candleArtists[0]['epochs'], [1])
        self.assertEqual(plotter.siteLineages, {0: [0, 1]})
        self.assertEqual(plotter.lineageEvents[0]['kind'], 'scout_replacement')
        self.assertFalse(any(e['kind'] == 'restart' for e in plotter.lineageEvents))
        with patch.object(optimizer, '_random', side_effect=[torch.tensor([[.5]], dtype=torch.float64),
                                                             torch.tensor([[.1]], dtype=torch.float64)]):
            optimizer.step()
        self.assertEqual(plotter.candleArtists[0]['site_ids'], [0, 1])
        self.assertEqual(plotter.candleArtists[0]['epochs'], [1, 2])

    def test_lineages_reconstruct_from_existing_history_and_descendant_anchor(self):
        calls = []
        optimizer = self.make(function=lambda m: (calls.append(1), 1.0)[1], n_sites=1,
                              n_elite_sites=0, n_foragers_site=2, n_scouts=0, stagnation_limit=2)
        optimizer.train(8, showProgress=False)
        count = len(calls)
        plotter = BeePlotter(candle_every=1, display=False)
        plotter.start(optimizer)
        self.assertEqual(plotter.siteLineages, {0: [0, 1, 2]})
        self.assertEqual(plotter.candleArtists[0]['epochs'][0], 1)
        plotter.selectSites([2])
        self.assertIn('Lineage 0', plotter.axes['site_candles'][2].get_title())
        self.assertEqual(plotter.candleArtists[2]['site_ids'], [0, 0, 1, 1, 2, 2])
        self.assertEqual(len(calls), count)
        plotter.selectSites()
        self.assertEqual(plotter.visibleSites, [0])

    def test_default_shows_all_initial_lineages_and_optional_paging_is_explicit(self):
        plotter = BeePlotter(display=False)
        optimizer = self.make(plotter, n_sites=8, n_scouts=0, stagnation_limit=100)
        optimizer.step()
        self.assertEqual(plotter.visibleSites, list(range(8)))
        self.assertEqual(len(plotter.axes['site_candles']), 8)
        self.assertEqual(plotter.sitePageCount, 1)
        with self.assertRaises(ValueError):
            plotter.selectSites(page=1)
        self.assertEqual(plotter.visibleSites, list(range(8)))
        with self.assertRaises(ValueError):
            BeePlotter(candle_sites_per_page=None, candle_page=1)

    def test_p_refresh_does_not_create_restart_or_drop_a_lineage(self):
        plotter = BeePlotter(display=False)
        optimizer = self.make(plotter, n_scouts=0, stagnation_limit=100)
        optimizer.train(2, showProgress=False)
        before = deepcopy(plotter.siteLineages)
        optimizer.model.problemConfig['p'] = -.5
        optimizer.refreshObjective()
        plotter.start(optimizer)
        self.assertEqual(plotter.siteLineages, before)
        self.assertEqual(plotter.lineageEvents, [])

    def test_whole_swarm_density_counts_every_initial_forager_scout_and_restart(self):
        plotter = BeePlotter(update_every=20, display=False)
        optimizer = self.make(plotter, stagnation_limit=1, function=lambda m: 1.0)
        optimizer.train(3, showProgress=False)
        self.assertEqual(set(plotter.axes), {'ci', 'weight_bands', 'site_candles'})
        self.assertEqual(plotter.ciEpochs, [0, 1, 2, 3])
        self.assertEqual(plotter.ciDensity.shape, (4, 60))
        torch.testing.assert_close(plotter.ciDensity.sum(dim=1), torch.ones(4, dtype=torch.float64))
        rows = [optimizer.initialState, *optimizer.history]
        self.assertEqual([r['candidate_objectives'].numel() for r in plotter.records], [3, 10, 10, 10])
        self.assertIn('restart', rows[2]['evaluations']['kinds'])
        for i, row in enumerate(rows):
            values = row['evaluations']['objectives']
            expected = torch.histogram(values, bins=plotter.ciBinEdges).hist / values.numel()
            torch.testing.assert_close(plotter.ciDensity[i], expected)
        self.assertEqual(plotter.renderCount, 2)

    def test_update_every_does_not_discard_history_or_local_samples(self):
        plotter = BeePlotter(update_every=3, candle_every=5, display=False)
        optimizer = self.make(plotter, n_scouts=0, stagnation_limit=100)
        optimizer.train(8, showProgress=False)
        self.assertEqual(plotter.renderCount, 4)  # epochs 1,3,6,8
        self.assertEqual([r['epoch'] for r in plotter.records], list(range(9)))
        for site_id in (0, 1, 2):
            self.assertEqual([p['epoch'] for p in plotter.candleData[site_id]], list(range(1, 9)))
            self.assertEqual(len(plotter.candleArtists[site_id]['boxes']), 3)  # 1,5,8

    def test_candidate_weight_statistics_include_all_trials_instead_of_just_retained_sites(self):
        plotter = BeePlotter(display=False)
        optimizer = self.make(plotter, ToyModel(width=2))
        optimizer.train(2, showProgress=False)
        for actual, raw in zip(plotter.records, [optimizer.initialState, *optimizer.history]):
            positions = raw['evaluations']['positions'].double()
            torch.testing.assert_close(actual['parameter_mean'], positions.mean(dim=0))
            torch.testing.assert_close(actual['parameter_variance'], positions.var(dim=0, unbiased=False))
        self.assertFalse(torch.allclose(
            plotter.records[1]['parameter_mean'], optimizer.history[0]['parameter_mean']))
        sites = BeePlotter(weight_population='sites', display=False)
        sites.start(optimizer)
        for actual, raw in zip(sites.records, [optimizer.initialState, *optimizer.history]):
            torch.testing.assert_close(actual['parameter_mean'], raw['parameter_mean'])
            torch.testing.assert_close(actual['parameter_variance'], raw['parameter_variance'])

    def test_weight_colors_variance_thickness_and_background_match_exact_records(self):
        plotter = BeePlotter(weight_limits=(-1, 1), variance_limit=.01, display=False)
        optimizer = self.make(plotter, ToyModel(width=2))
        optimizer.train(2, showProgress=False)
        means = torch.stack([r['parameter_mean'] for r in plotter.records])
        variances = torch.stack([r['parameter_variance'] for r in plotter.records])
        axis = plotter.axes['weight_bands']
        expected_best = torch.stack([r['best_position']
                                    for r in [optimizer.initialState, *optimizer.history]])
        torch.testing.assert_close(torch.from_numpy(axis.images[0].get_array().data.copy()), expected_best.T)
        for coordinate, collection in enumerate(axis.collections):
            torch.testing.assert_close(torch.from_numpy(
                collection.get_array().data.copy()), means[:, coordinate])
            for epoch, polygon in enumerate(collection.get_paths()):
                width = polygon.vertices[:, 1].max() - polygon.vertices[:, 1].min()
                self.assertAlmostEqual(width, .08 + .8 * min(float(variances[epoch, coordinate])/.01, 1))
        self.assertIs(axis.images[0].norm, axis.collections[0].norm)
        self.assertEqual(plotter.weightLimits, (-1, 1))
        self.assertEqual([t.get_text() for t in axis.get_yticklabels()],
                         ['0 · weight [0]', '1 · weight [1]', '2 · bias [0]'])

    def test_incumbent_background_survives_abandonment_of_the_best_site(self):
        plotter = BeePlotter(display=False)
        optimizer = self.make(plotter, ToyModel(target=.3), n_sites=1, n_elite_sites=0,
                              n_scouts=0, stagnation_limit=0)
        optimizer.train(2, showProgress=False)
        self.assertLess(optimizer.currentValue, optimizer.bestValue)
        background = plotter.axes['weight_bands'].images[0].get_array().data.copy()
        torch.testing.assert_close(torch.from_numpy(background), torch.full((1, 3), .3, dtype=torch.float64))
        self.assertEqual(plotter.candleData, {})  # Global restart batches are not local-forager candles.
        texts = [t.get_text() for ax in plotter.axes['site_candles'].values() for t in ax.texts]
        self.assertIn('No local forager samples yet', texts)

    def test_candle_quartiles_mean_extrema_and_local_center_use_only_its_foragers(self):
        plotter = BeePlotter(candle_every=1, display=False)
        optimizer = self.make(plotter)
        optimizer.train(4, showProgress=False)
        previous = dict(zip(optimizer.initialState['site_ids'].tolist(),
                        optimizer.initialState['site_objectives'].tolist()))
        for row in optimizer.history:
            evaluations = row['evaluations']
            local = torch.tensor([kind == 'forager' for kind in evaluations['kinds']])
            for site_id in evaluations['parent_site_ids'][local].unique().tolist():
                scores = evaluations['objectives'][local & (evaluations['parent_site_ids'] == site_id)]
                point = next(p for p in plotter.candleData[site_id] if p['epoch'] == row['epoch'])
                quantiles = torch.quantile(scores, torch.tensor([.25, .5, .75], dtype=torch.float64))
                torch.testing.assert_close(point['scores'], scores)
                self.assertEqual([point[k] for k in ('q1', 'median', 'q3')], quantiles.tolist())
                self.assertEqual((point['min'], point['max'], point['mean']),
                                 (float(scores.min()), float(scores.max()), float(scores.mean())))
                self.assertEqual(point['center'], max(previous[site_id], float(scores.max())))
            previous = dict(zip(row['site_ids'].tolist(), row['site_objectives'].tolist()))

    def test_candle_artists_encode_single_updates_and_spacing_never_pools_samples(self):
        plotter = BeePlotter(candle_every=2, candle_site_ids=[0], display=False)
        optimizer = self.make(plotter, n_sites=1, n_elite_sites=1, n_scouts=0, stagnation_limit=100)
        optimizer.train(5, showProgress=False)
        data = plotter.candleData[0]
        selected = [data[i-1] for i in (1, 2, 4, 5)]
        artists = plotter.candleArtists[0]
        self.assertEqual(len(artists['boxes']), 4)
        for point, box, median in zip(selected, artists['boxes'], artists['medians']):
            vertices = box.get_path().vertices
            self.assertAlmostEqual(float(vertices[:, 1].min()), point['q1'])
            self.assertAlmostEqual(float(vertices[:, 1].max()), point['q3'])
            self.assertEqual(list(median.get_ydata()), [point['median']] * 2)
            self.assertEqual(point['sample_count'], 4)
        torch.testing.assert_close(torch.as_tensor(artists['means'].get_offsets()[:, 1].copy()),
                                   torch.tensor([p['mean'] for p in selected], dtype=torch.float64))

    def test_site_colors_and_curves_follow_identity_when_ranks_change(self):
        plotter = BeePlotter(update_every=1, candle_site_ids=[0, 1, 2], display=False)
        optimizer = self.make(plotter, n_scouts=0, stagnation_limit=100)
        optimizer.train(2, showProgress=False)
        colors = dict(plotter.siteColors)
        self.assertNotEqual(plotter._site_color(0), plotter._site_color(10))
        optimizer.model.problemConfig['p'] = -.8
        optimizer.refreshObjective()
        plotter.afterStep(optimizer)
        for site_id in (0, 1, 2):
            self.assertEqual(plotter.siteColors[site_id], colors[site_id])
            line = next(line for line in plotter.axes['ci'].lines if line.get_label() == f'Site {site_id}')
            self.assertEqual(line.get_color(), colors[site_id])
            self.assertTrue(torch.isnan(torch.as_tensor(line.get_ydata())).any())
            box = plotter.candleArtists[site_id]['boxes'][0]
            self.assertEqual(tuple(box.get_facecolor()[:3]), tuple(colors[site_id][:3]))

    def test_retired_and_future_site_filters_and_site_paging(self):
        plotter = BeePlotter(candle_sites_per_page=2, display=False)
        optimizer = self.make(plotter, n_sites=5, n_scouts=0, stagnation_limit=100)
        optimizer.step()
        self.assertEqual(plotter.sitePageCount, 3)
        self.assertEqual(plotter.visibleSites, [0, 1])
        figure = plotter.figure
        plotter.selectSites(page=2)
        self.assertEqual(plotter.visibleSites, [4])
        self.assertIs(plotter.figure, figure)
        plotter.selectSites([999, 0])
        self.assertEqual(plotter.visibleSites, [999, 0])
        self.assertIn('No local forager samples yet', [t.get_text()
                      for t in plotter.axes['site_candles'][999].texts])
        before, renders = list(plotter.visibleSites), plotter.renderCount
        with self.assertRaises(ValueError):
            plotter.selectSites([0], page=1)
        self.assertEqual(plotter.visibleSites, before)
        self.assertEqual(plotter.renderCount, renders)

    def test_explicit_ci_limits_keep_full_population_denominator(self):
        plotter = BeePlotter(ci_limits=(-.001, 0), display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        self.assertTrue((plotter.ciDensity.sum(dim=1) < 1).all())
        self.assertEqual(plotter.axes['ci'].get_ylim(), (-.001, 0))

    def test_refresh_uses_only_rescored_sites_and_preserves_all_old_context_records(self):
        plotter = BeePlotter(display=False)
        optimizer = self.make(plotter, n_scouts=0, stagnation_limit=100)

        class Continuation:
            def afterStep(self, optimizer):
                if optimizer.epoch == 2:
                    optimizer.model.problemConfig['p'] = -.5
                    optimizer.refreshObjective()
        optimizer.continuationPolicy = Continuation()
        optimizer.train(3, showProgress=False)
        update, refresh = plotter.records[2:4]
        self.assertEqual((update['epoch'], refresh['epoch'], update['p'], refresh['p']), (2, 2, .8, -.5))
        self.assertEqual(refresh['candidate_objectives'].numel(), 3)
        expected = torch.histogram(
            optimizer.refreshHistory[0]['site_objectives'], bins=plotter.ciBinEdges).hist/3
        torch.testing.assert_close(plotter.ciDensity[2], expected)
        torch.testing.assert_close(refresh['parameter_mean'], optimizer.refreshHistory[0]['parameter_mean'])
        line = next(line for line in plotter.axes['ci'].lines if line.get_label() == 'Best CI')
        self.assertTrue(torch.isnan(torch.as_tensor(line.get_ydata())).any())
        self.assertEqual(plotter.candleData[0][-1]['p'], -.5)
        image = plotter.axes['weight_bands'].images[0].get_array().data
        torch.testing.assert_close(torch.from_numpy(
            image[:, 2].copy()), optimizer.refreshHistory[0]['best_position'])

    def test_refresh_before_first_update_uses_cached_sites_for_initial_display(self):
        optimizer = self.make()
        optimizer.refreshObjective()
        optimizer.train(1, showProgress=False)
        plotter = BeePlotter(display=False)
        plotter.start(optimizer)
        self.assertEqual(optimizer.initialState['evaluations']['objectives'].numel(), 0)
        self.assertEqual(plotter.records[0]['candidate_objectives'].numel(), 3)
        torch.testing.assert_close(plotter.ciDensity.sum(dim=1), torch.ones(2, dtype=torch.float64))

    def test_monitoring_views_and_renders_do_not_change_optimizer_or_rng_or_evaluation_count(self):
        a_model, b_model = ToyModel(width=2), ToyModel(width=2)
        calls = []
        plotter = BeePlotter(update_every=1, display=False)
        a = self.make(plotter, a_model, function=lambda m: (calls.append(1), objective(m))[1])
        b = self.make(None, b_model)
        rng = torch.get_rng_state().clone()
        a.train(3, showProgress=False)
        b.train(3, showProgress=False)
        self.assertEqual(len(calls), 33)
        torch.testing.assert_close(a.positions, b.positions)
        torch.testing.assert_close(a._generator.get_state(), b._generator.get_state())
        torch.testing.assert_close(torch.get_rng_state(), rng)
        self.assertEqual(a.bestValue, b.bestValue)
        plotter.selectParameters(tensor='bias')
        plotter.selectSites([0])
        plotter.selectSites()
        plotter.setParameterPage(0)
        self.assertEqual(len(calls), 33)

    def test_plot_data_are_independent_cpu_copies(self):
        plotter = BeePlotter(display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        history = deepcopy(optimizer.history[0])
        for row in plotter.records:
            for value in row.values():
                if isinstance(value, torch.Tensor):
                    self.assertEqual(value.device.type, 'cpu')
                    self.assertFalse(value.requires_grad)
        plotter.records[-1]['candidate_objectives'].add_(100)
        plotter.records[-1]['best_position'].add_(100)
        for values in plotter.records[-1]['foragers'].values():
            values.add_(100)
        torch.testing.assert_close(optimizer.history[0]['evaluations']
                                   ['objectives'], history['evaluations']['objectives'])
        torch.testing.assert_close(optimizer.history[0]['best_position'], history['best_position'])

    def test_parameter_selection_paging_and_stable_color_scales(self):
        plotter = BeePlotter(parameters_per_page=16, display=False)
        optimizer = self.make(plotter, ToyModel(width=40))
        optimizer.step()
        self.assertEqual(plotter.pageCount, 3)
        limits = plotter.weightLimits, plotter.varianceLimit
        plotter.setParameterPage(2)
        self.assertEqual(plotter.visibleParameters, list(range(32, 41)))
        self.assertEqual((plotter.weightLimits, plotter.varianceLimit), limits)
        plotter.selectParameters(tensor='bias')
        self.assertEqual(plotter.visibleParameters, [40])
        before = plotter.visibleParameters[:]
        for settings in [dict(tensor='missing'), dict(parameter_range=(0, 42)), dict(page=4)]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                plotter.selectParameters(**settings)
            self.assertEqual(plotter.visibleParameters, before)

    def test_none_displays_all_selected_parameters_and_rejects_other_pages(self):
        plotter = BeePlotter(parameters_per_page=None, display=False)
        optimizer = self.make(plotter, ToyModel(width=30))
        optimizer.step()
        self.assertEqual(plotter.pageCount, 1)
        self.assertEqual(plotter.visibleParameters, list(range(31)))
        self.assertEqual(len(plotter.axes['weight_bands'].collections), 31)
        with self.assertRaises(ValueError):
            plotter.setParameterPage(1)

    @unittest.skipUnless(importlib.util.find_spec('qucumber'), 'QuCumber is not installed')
    def test_real_rbm_ci_and_all_128_weights_including_all_biases(self):
        from models.nn_state import Model
        from utils.algebra import applyChannel_toPure
        from utils.channels import getDepolKraus
        from utils.entropies import coherentInformation
        torch.manual_seed(7)
        model = Model(dict(m=1, n=3, encoding='d-ary', modelType='RBM', modelSpec={'nh': 12}, p=.063))
        calls = []

        def ci(m):
            calls.append(1)
            return coherentInformation(applyChannel_toPure(m.getState(), getDepolKraus(m.problemConfig['p']), 3))
        plotter = BeePlotter(parameters_per_page=None, display=False)
        optimizer = self.make(plotter, model, function=ci)
        optimizer.train(2, showProgress=False)
        self.assertEqual(len(calls), 23)
        axis = plotter.axes['weight_bands']
        self.assertEqual(len(axis.collections), 128)
        self.assertEqual(axis.images[0].get_array().shape, (128, 3))
        labels = [label.get_text() for label in axis.get_yticklabels()]
        for info in optimizer.parameterInfo:
            for index in range(info['start'], info['stop']):
                self.assertIn(f"{index} · {info['name']} [{index-info['start']}]", labels)
        self.assertEqual(len(plotter.axes['site_candles']), 3)
        plotter.selectSites([0])
        self.assertEqual(len(calls), 23)

    def test_panel_toggles_skip_unneeded_copies(self):
        plotter = BeePlotter(weight_bands=False, site_candles=False, display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        self.assertEqual(set(plotter.axes), {'ci'})
        self.assertNotIn('parameter_mean', plotter.records[-1])
        self.assertNotIn('best_position', plotter.records[-1])
        self.assertNotIn('foragers', plotter.records[-1])
        plotter = BeePlotter(ci_distribution=False, site_trajectories=False,
                             weight_bands=False, display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        self.assertEqual(set(plotter.axes), {'site_candles'})
        plotter = BeePlotter(best_weight_background=False, display=False)
        optimizer = self.make(plotter)
        optimizer.step()
        self.assertEqual(len(plotter.axes['weight_bands'].images), 0)

    def test_constant_objective_and_zero_variance_have_visible_valid_scales(self):
        plotter = BeePlotter(display=False)
        optimizer = self.make(plotter, function=lambda m: 0.0, init_spread=0, initial_ngh=0, n_scouts=0)
        optimizer.step()
        self.assertEqual(plotter.varianceLimit, 0)
        self.assertLess(float(plotter.ciBinEdges[0]), 0)
        self.assertGreater(float(plotter.ciBinEdges[-1]), 0)
        polygon = plotter.axes['weight_bands'].collections[0].get_paths()[0]
        self.assertAlmostEqual(polygon.vertices[:, 1].ptp(), .08)
        self.assertEqual(plotter.candleData[0][0]['q1'], 0)

    def test_repeated_training_and_display_updates_reuse_the_same_figure(self):
        handle = MagicMock()
        with patch('IPython.get_ipython', return_value=object()), \
                patch('matplotlib.get_backend', return_value='module://matplotlib_inline.backend_inline'), \
                patch('IPython.display.display', return_value=handle) as display:
            plotter = BeePlotter(update_every=2)
            optimizer = self.make(plotter)
            optimizer.train(2, showProgress=False)
            figure = plotter.figure
            optimizer.train(1, showProgress=False)
            plotter.selectSites([0])
            self.assertIs(plotter.figure, figure)
            self.assertEqual(display.call_count, 1)
            self.assertEqual(handle.update.call_count, plotter.renderCount-1)

    def test_new_optimizer_and_zero_training_clear_previous_plot_data(self):
        plotter = BeePlotter(display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        replacement = optimizer.updateOptimConfig(dict(optimizerType='Bee', n_sites=2, seed=3))
        replacement.train(0, showProgress=False)
        self.assertEqual(plotter.records, [])
        self.assertEqual(plotter.ciDensity.shape, (0, 60))
        replacement.train(1, showProgress=False)
        self.assertEqual([r['epoch'] for r in plotter.records], [0, 1])
        self.assertEqual(plotter.records[0]['candidate_objectives'].numel(), 2)

    def test_failed_update_keeps_last_successful_display(self):
        plotter = BeePlotter(update_every=20, display=False)
        optimizer = self.make(plotter)
        optimizer.train(2, showProgress=False)
        before = len(plotter.records), plotter.renderCount
        optimizer.objective = lambda m: float('nan')
        with self.assertRaises(FloatingPointError):
            optimizer.train(1, showProgress=False)
        self.assertEqual((len(plotter.records), plotter.renderCount), before)

    def test_bad_model_dependent_views_fail_before_any_objective_call(self):
        for options in [dict(parameter_tensor='missing'), dict(parameter_page=2),
                        dict(parameter_range=(0, 20)), dict(candle_page=2, candle_sites_per_page=6)]:
            plotter = BeePlotter(display=False, **options)
            optimizer = self.make(plotter, function=lambda m: self.fail('Must validate first.'))
            with self.subTest(options=options), self.assertRaises(ValueError):
                optimizer.train(1, showProgress=False)
            self.assertEqual(optimizer.epoch, 0)

    def test_invalid_settings_and_wrong_backend(self):
        for options in [dict(update_every=0), dict(update_every=True), dict(ci_bins=1),
                        dict(parameters_per_page=0), dict(parameters_per_page=None, parameter_page=1),
                        dict(candle_every=0), dict(candle_sites_per_page=0), dict(candle_page=-1),
                        dict(candle_site_ids=[]), dict(candle_site_ids=[0, 0]), dict(candle_site_ids=[True]),
                        dict(weight_population='foragers'), dict(variance_limit=0), dict(ci_limits=(1, 1)),
                        dict(ci_distribution=False, site_trajectories=False, weight_bands=False, site_candles=False)]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                BeePlotter(**options)
        for options in [dict(site_candles=1), dict(candle_points='yes'), dict(site_trajectories=1),
                        dict(site_distances=1), dict(site_radii='yes'),
                        dict(weight_population=1), dict(candle_site_ids=0), dict(variance_limit=True),
                        dict(weight_limits='auto')]:
            with self.subTest(options=options), self.assertRaises(TypeError):
                BeePlotter(**options)
        plotter = BeePlotter(display=False)
        optimizer = generateOptimizer(ToyModel(), dict(optimizerType='PSO'),
                                      objective=objective, graphingPolicy=plotter)
        with self.assertRaises(TypeError):
            optimizer.train(1, showProgress=False)


if __name__ == '__main__':
    unittest.main()
