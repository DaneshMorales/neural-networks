"""Run from the repository root: python -m unittest discover -s Runner/tests.

Only tiny temporary runs are trained. The catalog's full budgets are not run.
"""

import ast
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch


RUNNER = Path(__file__).resolve().parents[1]


class RunnerTests(unittest.TestCase):
    """Check the case catalog and real Bee/Adam data, plots and checkpoints."""

    @classmethod
    def setUpClass(cls):
        """Load definitions/literal settings, never notebook run calls; CPU only."""
        cls.notebook = json.loads((RUNNER / 'run.ipynb').read_text())
        cls.namespace = {
            '__name__': 'runner_notebook',
            'PROJECT_ROOT': Path.cwd(),
        }
        cls.cpu_only = patch('torch.cuda.is_available', return_value=False)
        cls.cpu_only.start()
        for cell in cls.notebook['cells']:
            if cell['cell_type'] == 'code':
                tree = ast.parse(''.join(cell['source']))
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        try:
                            ast.literal_eval(node.value)
                        except (ValueError, TypeError):
                            continue
                    elif not isinstance(
                        node,
                        (
                            ast.Import,
                            ast.ImportFrom,
                            ast.FunctionDef,
                            ast.ClassDef,
                        ),
                    ):
                        continue
                    exec(
                        compile(
                            ast.Module(body=[node], type_ignores=[]),
                            '<notebook definitions>',
                            'exec',
                        ),
                        cls.namespace,
                    )

    @classmethod
    def tearDownClass(cls):
        """Remove the CPU-only test override."""
        cls.cpu_only.stop()

    def config(self, filename):
        """Read a catalog setting, without changing the source JSON."""
        return json.loads((RUNNER / 'settings' / filename).read_text())

    def run_small(self, config, *, live=False):
        """Train two updates per stage in a temporary directory; capture stages."""
        if config['problemConfig']['modelType'] == 'RBM':
            config['problemConfig']['modelSpec']['nh'] = 2
        config['epochs'] = {'Bee': 2, 'Adam': 2}
        config['seeds'] = [7]
        config['beeConfig'].update(
            n_sites=2,
            n_elite_sites=1,
            n_scouts=3,
            n_foragers_site=2,
            n_foragers_elite=3,
        )
        stages = []
        original = self.namespace['save_stage']

        def capture(optimizer, *args):
            stages.append(optimizer)
            return original(optimizer, *args)

        temporary = tempfile.TemporaryDirectory(prefix='runner_test_')
        self.addCleanup(temporary.cleanup)
        config_path = Path(temporary.name) / 'smoke.json'
        config_path.write_text(json.dumps(config))
        with patch.dict(self.namespace, save_stage=capture):
            folder, summaries = self.namespace['runner_function'](
                [config_path],
                plot_all=live,
                output_root=Path(temporary.name) / 'output',
            )
        self.assertEqual(
            [row['status'] for row in summaries], ['completed'] * 2
        )
        return folder, summaries, stages

    def test_catalog_matches_pdf_scope(self):
        """Check complete main/optional scope, budgets and exact extra-seed cards."""
        configs = [
            json.loads(path.read_text())
            for path in (RUNNER / 'settings').rglob('*.json')
        ]
        main = [
            config for config in configs if config['profile'] in ('T0', 'R1')
        ]
        self.assertEqual(len(main), 111)
        self.assertEqual(sum(len(config['seeds']) for config in main), 363)
        optional = [config for config in configs if config['profile'] == 'A1']
        self.assertEqual(sum(len(config['seeds']) for config in optional), 9)
        self.assertTrue(
            all(config['adamConfig']['lr'] == 0.0003 for config in optional)
        )
        extras = {
            (config['problemConfig'].get('N'), config['problemConfig']['n'])
            for config in main
            if len(config['seeds']) == 6
        }
        self.assertEqual(
            extras,
            {
                (0.0, 1),
                (0.1, 4),
                (0.3, 3),
                (0.3, 4),
                (0.4, 3),
                (0.4, 4),
                (0.5, 1),
                (0.5, 3),
                (0.5, 4),
                (0.5, 5),
            },
        )
        for config in main + optional:
            self.assertEqual(config['epochs'], {'Bee': 2000, 'Adam': 1000})
            self.assertEqual(
                config['continuationConfig'] is not None,
                config['profile'] == 'T0',
            )
        arrays = [
            value
            for key, value in self.namespace.items()
            if key.endswith(('_configs_threshold', '_configs_reproduce'))
            and isinstance(value, list)
        ]
        self.assertEqual(sum(map(len, arrays)), 111)
        for paths in arrays:
            for filename in paths:
                self.assertTrue(
                    (self.namespace['PROJECT_ROOT'] / filename).is_file()
                )

    def test_printed_paper_numbers_and_missing_values(self):
        """Preserve exact reference p, printed rate, rounding tolerance and NR."""
        paper = self.config('Depol/depol_reproduce_n4.json')['paper']
        self.assertEqual(paper['p'], 0.063075)
        self.assertEqual(paper['RBM']['ci_per_use'], 0.00079479)
        self.assertEqual(paper['FF']['ci'], 0.00341724)
        self.assertEqual(paper['FF']['match_tolerance'], 5e-9)
        missing = self.config('GAD/gad_reproduce_N0.3_n5.json')['paper']
        self.assertIsNone(missing['FF']['ci_per_use'])
        self.assertIsNotNone(missing['p'])

    def test_ff_runs_both_stages_with_portable_checkpoint_and_rate_units(self):
        """Exercise JSON activations, plots, rate histories and FF reconstruction."""
        config = self.config('FF/ff_gad_example.json')
        folder, summaries, stages = self.run_small(config)
        for optimizer, summary in zip(stages, summaries):
            stage_folder = folder / summary['folder']
            model = self.namespace['load_best_model'](
                stage_folder / 'best_model.pt'
            )
            self.assertEqual(model.problemConfig['modelType'], 'FF')
            self.assertEqual(tuple(model.getState().shape), (8, 4))
            self.assertEqual(
                model.problemConfig['modelSpec']['hidden_layers'][0],
                (6, 'Cosine'),
            )
            self.assertEqual(summary['objective_units'], 'bits/use')
            self.assertAlmostEqual(
                summary['our_CI_per_use'], summary['our_CI'] / 2
            )
            self.assertAlmostEqual(
                float(optimizer.objective(model)),
                summary['our_CI_per_use'],
                places=10,
            )
            payload = json.loads(
                gzip.decompress((stage_folder / 'history.json.gz').read_bytes())
            )
            self.assertEqual(payload['objective_units'], 'bits/use')
            panel = (
                'ci'
                if optimizer.optimConfig['optimizerType'] == 'Bee'
                else 'ci_vs_epoch'
            )
            self.assertEqual(
                optimizer.graphingPolicy.axes[panel].get_ylabel(),
                'CI (bits/use)',
            )
        self.assertEqual(stages[0].currentP, stages[1].history[0]['p'])

    def test_fixed_p_keeps_every_member_and_reloads_checkpoints(self):
        """Check all candidate scores survive, all coordinates go, and plots save."""
        folder, summaries, stages = self.run_small(
            self.config('Depol/depol_reproduce_n3.json')
        )
        bee, adam = stages
        self.assertIsNone(bee.continuationPolicy)
        self.assertIsNone(adam.continuationPolicy)
        self.assertIsNotNone(bee.bees)
        self.assertEqual(bee.positions.ndim, 2)
        for optimizer, summary in zip(stages, summaries):
            stage_folder = folder / summary['folder']
            for filename in (
                'best_model.pt',
                'history.csv',
                'history.json.gz',
                'convergence.png',
                'summary.json',
                'training.log',
            ):
                self.assertTrue((stage_folder / filename).is_file(), filename)
            payload = json.loads(
                gzip.decompress((stage_folder / 'history.json.gz').read_bytes())
            )
            self.assertTrue(payload['plot_records'])
            self.assertEqual(optimizer.graphingPolicy.renderCount, 1)
            self.assertTrue(summary['checkpoint_verified'])
            self.assertAlmostEqual(
                summary['our_CI_at_paper_p'], summary['our_CI'], places=10
            )
            model = self.namespace['load_best_model'](
                stage_folder / 'best_model.pt'
            )
            self.assertAlmostEqual(
                float(self.namespace['compute_ci'](model)),
                summary['our_CI'],
                places=10,
            )
        records = [bee.initialState] + bee.history + bee.refreshHistory
        for record, plotted in zip(records, bee.graphingPolicy.records):
            self.assertNotIn('positions', record)
            self.assertNotIn('positions', record['evaluations'])
            mask = torch.tensor(
                [kind != 'incumbent' for kind in record['evaluations']['kinds']]
            )
            torch.testing.assert_close(
                plotted['candidate_objectives'],
                record['evaluations']['objectives'][mask],
            )
        self.assertTrue(bee.graphingPolicy.records[-1]['foragers'])
        self.assertIn('site_distances', bee.graphingPolicy.records[-1])
        self.assertIn('parameter_variance', bee.graphingPolicy.records[-1])
        self.assertEqual(len(adam.graphingPolicy.gradientHistory), 2)
        monitor = adam.graphingPolicy
        self.assertEqual([row['epoch'] for row in monitor._points()], [3, 4])
        self.assertFalse(
            any(row['event'] == 'initial' for row in monitor.pRecords)
        )
        for name in (
            'ci_vs_epoch',
            'ci_vs_epoch_zoom',
            'gradient_heatmap',
            'p_vs_epoch',
        ):
            self.assertEqual(monitor.axes[name].get_xlim(), (2.5, 4.5))
            ticks = monitor.axes[name].get_xticks()
            self.assertEqual(
                [tick for tick in ticks if 2.5 <= tick <= 4.5], [3, 4]
            )
        torch.testing.assert_close(
            torch.tensor(monitor.axes['ci_vs_epoch'].lines[0].get_xdata()),
            torch.tensor([3, 4]),
        )
        bee_monitor = bee.graphingPolicy
        self.assertEqual(bee_monitor.figure.get_figwidth(), 20.0)
        heights = bee_monitor._grid.get_height_ratios()
        self.assertEqual(
            heights[bee_monitor.axes['ci'].get_subplotspec().rowspan.start], 5.0
        )
        for name in ('ci', 'ci_zoom', 'ci_vs_p', 'ci_vs_p_zoom'):
            candidates = [
                collection
                for collection in bee_monitor.axes[name].collections
                if collection.get_label()
                in ('_candidate_points', 'Population samples')
            ]
            self.assertTrue(candidates)
            self.assertTrue(
                all(
                    collection.get_sizes()[0] == 14.0
                    for collection in candidates
                )
            )

    def test_continuation_clock_and_policy_survive_handoff(self):
        """A fresh Adam backend must not restart the growth window or epoch clock."""
        _, _, (bee, adam) = self.run_small(
            self.config('Depol/depol_threshold_n1.json')
        )
        self.assertIs(bee.continuationPolicy, adam.continuationPolicy)
        self.assertEqual((bee.epoch, adam.epoch), (2, 4))
        self.assertIs(bee.continuationHistory[0], adam.continuationHistory[0])
        epochs = [row['epoch'] for row in adam.continuationPolicy.windowHistory]
        self.assertEqual(epochs, [1, 2, 3, 4])
        self.assertEqual(len(adam.adam.state), len(adam.parameters))
        self.assertTrue(
            all(
                row['epoch'] > bee.epoch for row in adam.graphingPolicy.pRecords
            )
        )

    def test_live_plotting_preserves_data(self):
        """Live mode draws during training and retains the same update count."""
        _, _, stages = self.run_small(
            self.config('Depol/depol_reproduce_n3.json'), live=True
        )
        for optimizer in stages:
            self.assertGreaterEqual(optimizer.graphingPolicy.renderCount, 2)
            self.assertEqual(len(optimizer.history), 2)

    def test_p_refresh_keeps_both_contexts_without_coordinates(self):
        """Collect old-p and new-p member scores even after discarding weights."""
        config = self.config('Depol/depol_threshold_n1.json')
        config['beeConfig'].update(
            n_sites=2,
            n_elite_sites=1,
            n_scouts=2,
            n_foragers_site=2,
            n_foragers_elite=2,
        )
        namespace = self.namespace
        optimizer = namespace['generateOptimizer'](
            namespace['Model'](config['problemConfig']),
            config['beeConfig'],
            objective=namespace['CIObjective']('T0'),
        )
        monitor = namespace['RunnerBeePlotter'](
            **namespace['DEFAULT_BEE_PLOT_CONFIG']
        )
        optimizer.graphingPolicy = monitor
        monitor.start(optimizer)
        optimizer.step()
        optimizer.updateP(0.06301)
        optimizer.step()
        monitor.final_plot = True
        monitor.finish(optimizer)
        namespace['plt'].close(monitor.figure)
        self.assertEqual(
            {row['objective_version'] for row in monitor.records}, {0, 1}
        )
        self.assertTrue(
            any(row['event'] == 'refresh' for row in monitor.records)
        )
        self.assertNotIn('positions', optimizer.refreshHistory[0])
        self.assertEqual(len(monitor.records), 4)
        adam = optimizer.updateOptimConfig(config['adamConfig'])
        adam.graphingPolicy = None
        adam.train(1, showProgress=False)
        self.assertEqual(adam.history[0]['p'], optimizer.currentP)
        self.assertEqual(adam.history[0]['p'], 0.06301)

    def test_paper_comparison_uses_rate_precision_and_scope(self):
        """Compare RBM and FF independently, and reject a changed n."""
        config = self.config('Depol/depol_reproduce_n4.json')
        namespace = self.namespace
        model = namespace['Model'](config['problemConfig'])
        rate = config['paper']['FF']['ci_per_use']

        def paper_value(probe):
            self.assertEqual(probe.problemConfig['p'], config['paper']['p'])
            return torch.tensor(4 * rate, dtype=torch.float64)

        with patch.dict(namespace, compute_ci=paper_value):
            result = namespace['paper_comparison'](model, config['paper'])
            self.assertEqual(result['FF_result'], 'Match')
            self.assertEqual(result['RBM_result'], 'Above')
            model.problemConfig['n'] = 5
            result = namespace['paper_comparison'](model, config['paper'])
            self.assertEqual(result['FF_result'], 'Not comparable')
            self.assertIsNone(result['our_CI_at_paper_p'])

    def test_all_channels_preserve_ci_and_p_gradients(self):
        """Check the actual CI objective reaches model parameters and channel p."""
        compute_ci, model_type = (
            self.namespace['compute_ci'],
            self.namespace['Model'],
        )
        torch.set_num_threads(1)
        for channel, extra in [
            ('Depol', {}),
            ('GAD', {'N': 0.1}),
            ('Dephrasure', {'q': 0.1}),
            ('TwoPauli', {}),
            ('IndepXZ', {}),
        ]:
            torch.manual_seed(7)
            config = self.config('Depol/depol_threshold_n1.json')[
                'problemConfig'
            ]
            config.update(
                channelType=channel,
                p=torch.tensor(0.1, dtype=torch.float64, requires_grad=True),
                **extra,
            )
            model = model_type(config)
            for parameter in model.getParams():
                parameter.requires_grad_(True)
            value = compute_ci(model)
            gradients = torch.autograd.grad(
                value, [model.problemConfig['p']] + list(model.getParams())
            )
            self.assertTrue(torch.isfinite(value))
            self.assertTrue(
                all(torch.isfinite(gradient).all() for gradient in gradients)
            )

    def test_failure_is_logged_and_never_called_below(self):
        """A numerical failure records partial history, not a false comparison."""
        config = self.config('Depol/depol_reproduce_n3.json')
        config['seeds'], config['epochs'] = [7], {'Bee': 1, 'Adam': 1}
        with tempfile.TemporaryDirectory(prefix='runner_failure_') as temporary:
            path = Path(temporary) / 'failure.json'
            path.write_text(json.dumps(config))

            def fail_ci(model):
                raise FloatingPointError('test failure')

            with patch.dict(self.namespace, compute_ci=fail_ci):
                _, summaries = self.namespace['runner_function'](
                    [path], output_root=Path(temporary) / 'output'
                )
            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0]['status'], 'failed')
            self.assertEqual(summaries[0]['FF_result'], 'Not evaluated')


if __name__ == '__main__':
    unittest.main()
