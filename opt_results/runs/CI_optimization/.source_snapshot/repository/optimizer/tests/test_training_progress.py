"""Check real tqdm output, cached scores, and completed-epoch reporting."""
from io import StringIO
import unittest
from unittest.mock import patch

from tqdm import tqdm

from optimizer import generateOptimizer
from test_pso_optimizer import ToyModel, objective


class ProgressTests(unittest.TestCase):
    def make(self, kind='PSO', function=objective):
        config = {'optimizerType': kind}
        if kind == 'PSO':
            config.update(num_particles=4, seed=7, init_spread=0.1)
        return generateOptimizer(ToyModel(), config, objective=function)

    def capture_bars(self):
        stream, bars = StringIO(), []
        def factory(*args, **kwargs):
            kwargs.update(file=stream, mininterval=0, miniters=1, dynamic_ncols=False, ncols=130)
            bar = tqdm(*args, **kwargs)
            bars.append(bar)
            return bar
        return patch('tqdm.auto.tqdm', side_effect=factory), stream, bars

    def test_adam_and_pso_show_scores_without_extra_objective_calls(self):
        for kind, expected_calls in [('Adam', 6), ('PSO', 16)]:
            calls = []
            optimizer = self.make(kind, lambda model: (calls.append(1), objective(model))[1])
            capture, stream, bars = self.capture_bars()
            with self.subTest(kind=kind), capture:
                history = optimizer.train(3)
            self.assertIs(history, optimizer.history)
            self.assertEqual(len(calls), expected_calls)
            self.assertEqual(bars[0].n, 3)
            self.assertIn(f'{kind} Epoch 3/3', stream.getvalue())
            self.assertIn(f'CI={optimizer.currentValue:.8g}', bars[0].postfix)
            self.assertIn(f'bestCI={optimizer.bestValue:.8g}', bars[0].postfix)
            self.assertIn('p=0.8', bars[0].postfix)
            self.assertEqual(stream.getvalue().count('\n'), 1)

    def test_repeated_train_starts_at_existing_epoch(self):
        optimizer = self.make()
        capture, stream, bars = self.capture_bars()
        with capture:
            optimizer.train(2)
            optimizer.train(3)
        self.assertEqual([(bar.initial, bar.total, bar.n) for bar in bars], [(0, 2, 2), (2, 5, 5)])
        self.assertIn('PSO Epoch 5/5', stream.getvalue())

    def test_disabled_progress_creates_no_bar(self):
        optimizer = self.make()
        with patch('tqdm.auto.tqdm', side_effect=AssertionError('Should be silent.')):
            optimizer.train(2, showProgress=False)
        self.assertEqual(optimizer.epoch, 2)

    def test_zero_epochs_omits_unevaluated_scores(self):
        optimizer = self.make(function=lambda m: self.fail('No evaluation for zero epochs.'))
        capture, stream, bars = self.capture_bars()
        with capture:
            self.assertEqual(optimizer.train(0), [])
        self.assertEqual(bars[0].n, 0)
        self.assertNotIn('CI=', stream.getvalue())
        self.assertNotIn('p=', stream.getvalue())

    def test_continuation_displays_refreshed_ci_with_its_new_p(self):
        optimizer = self.make()
        class Continuation:
            def afterStep(self, optimizer):
                optimizer.model.problemConfig['p'] = -0.2
                optimizer.refreshObjective()
        optimizer.continuationPolicy = Continuation()
        capture, _, bars = self.capture_bars()
        with capture:
            optimizer.train(1)
        self.assertEqual(optimizer.history[0]['p'], 0.8)
        self.assertIn('p=-0.2', bars[0].postfix)
        self.assertIn(f'CI={optimizer.currentValue:.8g}', bars[0].postfix)
        self.assertIn(f'bestCI={optimizer.bestValue:.8g}', bars[0].postfix)

    def test_policy_failure_shows_completed_update_and_closes_before_finish(self):
        optimizer = self.make()
        capture, _, bars = self.capture_bars()
        finished = []
        class Graph:
            def start(self, optimizer):
                pass
            def afterStep(self, optimizer):
                raise RuntimeError('plot failed')
            def finish(self, optimizer):
                finished.append(bars[0].disable)
        optimizer.graphingPolicy = Graph()
        with capture, self.assertRaisesRegex(RuntimeError, 'plot failed'):
            optimizer.train(3)
        self.assertEqual(optimizer.epoch, 1)
        self.assertEqual(bars[0].n, 1)
        self.assertEqual(finished, [True])


if __name__ == '__main__':
    unittest.main()
