"""Setup checks only: synthetic channels and toy optimization, no production study.

From opt_results, in the notebook's numerical runtime:
    python test_threshold_setup.py
"""
from pathlib import Path
import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest

import torch
torch.set_num_threads(1)

HERE = Path(__file__).resolve().parent
# For validation before installation, supply only the explicitly authorized repo.
REPO = Path(os.environ['THRESHOLD_REPO']) if 'THRESHOLD_REPO' in os.environ else HERE.parent
for folder in (REPO, REPO / 'utils'):
    sys.path.insert(0, str(folder))
if 'THRESHOLD_STAGED_CHANNELS' in os.environ:
    spec = importlib.util.spec_from_file_location('utils.channels', os.environ['THRESHOLD_STAGED_CHANNELS'])
    module = importlib.util.module_from_spec(spec)
    sys.modules['utils.channels'] = module
    spec.loader.exec_module(module)

os.chdir(REPO)
NS = {}
notebook = json.loads((HERE / 'threshold_run.ipynb').read_text())
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        if source.startswith("print(f'Study:"):
            continue
        exec(compile(source, '<threshold notebook>', 'exec'), NS)

from utils.channels import getGADKraus, getDepolKraus, getTwoPKraus, getIndepKraus
from utils.algebra import applyChannel_toPure
from utils.entropies import coherentInformation
from optimizer.factory import generateOptimizer
from optimizer.continuation_policy.grad_policy import GradPolicy
from optimizer.continuation_policy.naive_policy import NaivePolicy


class GADTests(unittest.TestCase):
    def test_trace_preservation_identity_and_analytic_action(self):
        rho = torch.tensor([[.6, .1+.2j], [.1-.2j, .4]], dtype=torch.complex128)
        eye = torch.eye(2, dtype=torch.complex128)
        for population in (0., .1, .5, .9, 1.):
            for gamma in (0., .2, .75, 1.):
                with self.subTest(N=population, gamma=gamma):
                    kraus = getGADKraus(population, gamma)
                    self.assertEqual(tuple(kraus.shape), (4, 2, 2))
                    self.assertEqual(kraus.dtype, torch.complex128)
                    torch.testing.assert_close(sum(k.conj().T @ k for k in kraus), eye)
                    actual = sum(k @ rho @ k.conj().T for k in kraus)
                    retained = (1-gamma)**.5
                    expected = torch.tensor([
                        [(1-gamma)*.6+gamma*(1-population), retained*(.1+.2j)],
                        [retained*(.1-.2j), (1-gamma)*.4+gamma*population]], dtype=torch.complex128)
                    torch.testing.assert_close(actual, expected)

    def test_invalid_parameters(self):
        for value in (-.1, 1.1, float('nan'), float('inf'), True, [0.2], 0.1j):
            for arguments in ((value, .2), (.2, value)):
                with self.subTest(arguments=arguments):
                    with self.assertRaises((TypeError, ValueError, RuntimeError)):
                        getGADKraus(*arguments)

    def test_ci_gradient_matches_finite_difference(self):
        psi = torch.diag(torch.tensor([.5**.5, .5**.5], dtype=torch.complex128))
        def objective(gamma):
            return coherentInformation(applyChannel_toPure(psi, getGADKraus(.3, gamma), 1))
        gamma = torch.tensor(.23, dtype=torch.float64, requires_grad=True)
        actual, = torch.autograd.grad(objective(gamma), gamma)
        h = 1e-6
        numerical = (objective(.23+h)-objective(.23-h))/(2*h)
        torch.testing.assert_close(actual, numerical, atol=1e-7, rtol=1e-6)

    def test_all_channels_work_with_the_existing_model_and_p_gradient(self):
        from models.nn_state import Model
        from optimizer.factory import generateOptimizer
        for channel, population in [('Depol', None), ('TwoPauli', None), ('IndepXZ', None),
                                     ('GAD', 0.), ('GAD', .5), ('GAD', 1.)]:
            with self.subTest(channel=channel, N=population):
                torch.manual_seed(7)
                config = dict(NS['PROBLEM'], n=1, p=.1 if channel == 'GAD' else .02,
                              channelType=channel)
                if population is not None:
                    config['N'] = population
                model = Model(config)
                optimizer = generateOptimizer(model, NS['ADAM'], objective=NS['computeCI'])
                optimizer.refreshObjective()  # Score only: no parameter updates.
                self.assertTrue(torch.isfinite(torch.tensor(optimizer.bestValue)))
                self.assertTrue(torch.isfinite(torch.tensor(optimizer.getPGradient())))

    def test_maximum_configured_n_forward_and_gamma_gradient(self):
        # Forward/derivative validation only; no parameter update or study files.
        from models.nn_state import Model
        torch.manual_seed(7)
        model = Model(dict(NS['PROBLEM'], n=5, p=.2, N=.5, channelType='GAD'))
        gamma = torch.tensor(.2, dtype=torch.float64, requires_grad=True)
        model.problemConfig['p'] = gamma
        ci = NS['computeCI'](model)
        gradient, = torch.autograd.grad(ci, gamma)
        self.assertTrue(bool(torch.isfinite(ci)))
        self.assertTrue(bool(torch.isfinite(gradient)))


class ToyModel:
    def __init__(self, config=None):
        self.problemConfig = dict(config or dict(p=.05))
        self.weight = torch.nn.Parameter(torch.tensor([.05, -.05], dtype=torch.float64))
        self.parameterNames = ['weight']
    def getParams(self):
        return [self.weight]
    def setParams(self, position):
        with torch.no_grad():
            self.weight.copy_(position.reshape_as(self.weight))


def toy_ci(model):
    w = model.weight
    return .4-(w[0]-.3)**2-(w[1]+.2)**2-4*model.problemConfig['p']


class PersistenceTests(unittest.TestCase):
    def test_live_progress_exports_only_task_scalars_and_a_plot(self):
        names = ('STUDY_ROOT', '_live_job', '_live_started', '_live_lines', '_live_status')
        original = {name: NS[name] for name in names}
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                NS.update(STUDY_ROOT=root, _live_job=dict(attempt=1, total_attempts=2),
                          _live_started=time.monotonic(), _live_lines=[], _live_status={})
                (root/'Depol/n1/seed7').mkdir(parents=True)
                optimizer = generateOptimizer(ToyModel(), self.config('Adam'), objective=toy_ci)
                optimizer.refreshObjective()
                records = [dict(phase='Adam', epoch=0, local_epoch=0, event='initial',
                    objective_version=1, p=.05, best_objective=optimizer.bestValue,
                    dci_dp=None, objective=optimizer.currentValue, population_mean=None, population_std=None)]
                NS['publish_progress'](optimizer, dict(key='Depol', channel='Depol'), 1, 7,
                                       records, None, force=True)
                status = json.loads((root/'progress.json').read_text())
                self.assertEqual(status['best_ci'], optimizer.bestValue)
                self.assertNotIn('flat_parameters', status)
                self.assertNotIn('positions', status)
                for name in ('progress.html', 'training.log', 'live_convergence.png',
                             'Depol/n1/seed7/trace.csv.gz'):
                    self.assertTrue((root/name).is_file(), name)
        finally:
            NS.update(original)

    def policy(self):
        return GradPolicy(growth_threshold=1e-12, target_ci=-.4, min_ci=-1,
                          max_step=.1, max_p=.8)

    def config(self, phase):
        if phase == 'Adam':
            return dict(optimizerType=phase, lr=.1, backprop_through_updates=False)
        return dict(optimizerType=phase, n_sites=3, n_elite_sites=1,
                    n_foragers_site=2, n_foragers_elite=3, n_scouts=2,
                    min_param_value=-2., max_param_value=2., init_spread=.1, seed=7)

    def test_pruning_preserves_search_and_continuation(self):
        for phase in ('Bee', 'Adam'):
            baseline = generateOptimizer(ToyModel(), self.config(phase), objective=toy_ci,
                                         continuationPolicy=self.policy())
            pruned = generateOptimizer(ToyModel(), self.config(phase), objective=toy_ci,
                                       continuationPolicy=self.policy())
            for _ in range(8):
                baseline.step()
                pruned.step()
                NS['prune_population_history'](pruned)
                torch.testing.assert_close(NS['pack'](baseline.model), NS['pack'](pruned.model), rtol=0, atol=0)
                self.assertEqual(baseline.bestValue, pruned.bestValue)
                self.assertEqual(baseline.currentP, pruned.currentP)
                self.assertEqual(baseline.continuationHistory, pruned.continuationHistory)
                self.assertEqual(pruned.history, [])
                if phase == 'Bee':
                    self.assertEqual(pruned.refreshHistory, [])
                    self.assertFalse(any(isinstance(v, torch.Tensor) for v in pruned.initialState.values()))

    def test_zero_crossing_checkpoint_and_replay(self):
        saved_model, saved_objective = NS['Model'], NS['computeCI']
        NS['Model'], NS['computeCI'] = ToyModel, toy_ci
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                for phase in ('Bee', 'Adam'):
                    records = []
                    optimizer = generateOptimizer(ToyModel(), self.config(phase), objective=toy_ci,
                                                  continuationPolicy=NaivePolicy(every_epochs=1, p_step=.1, max_p=.8))
                    best, winner, report = NS['run_phase'](
                        optimizer, dict(cap=.8, channel='Depol'), 1, 7, root/phase,
                        'toy-test', None, None, 0, 0, records, replay_epochs=3)
                    self.assertEqual(report['epochs'], 3)
                    self.assertIsNotNone(best)
                    checkpoint = NS['load_best'](root/phase, 'toy-test')
                    restored = ToyModel(checkpoint['problemConfig'])
                    restored.setParams(checkpoint['flat_parameters'])
                    self.assertAlmostEqual(float(toy_ci(restored).detach()), checkpoint['ci'], places=12)
                    self.assertGreater(checkpoint['ci'], NS['CI_MARGIN'])
                    self.assertTrue(any(r['best_objective'] < 0 for r in records))
                    self.assertEqual(optimizer.history, [])
                    trace = root/phase/'trace.csv.gz'
                    NS['save_trace'](trace, records)
                    self.assertEqual(NS['read_trace'](trace), records)
                    # Repeat fixed counts: every retained scalar must reproduce.
                    repeated = []
                    other = generateOptimizer(ToyModel(), self.config(phase), objective=toy_ci,
                                              continuationPolicy=NaivePolicy(every_epochs=1, p_step=.1, max_p=.8))
                    NS['run_phase'](other, dict(cap=.8, channel='Depol'), 1, 7,
                                    root/(phase+'_replay'), 'toy-test', None, None,
                                    0, 0, repeated, replay_epochs=3)
                    self.assertEqual(records, repeated)
                    NS['plot_run'](records, dict(key='Synthetic setup check', channel='Depol'),
                                   1, 7, root/phase/'convergence.png')
                    self.assertTrue((root/phase/'convergence.png').is_file())
        finally:
            NS['Model'], NS['computeCI'] = saved_model, saved_objective

    def test_attempt_files_summary_and_completed_attempt_skip(self):
        original = {k: NS[k] for k in ('Model', 'computeCI', 'STUDY_ROOT', 'CASES', 'N_RANGE', 'SEEDS')}
        NS['Model'], NS['computeCI'] = ToyModel, toy_ci
        case = dict(key='Depol', channel='Depol', start=.02, cap=.25, step=.001)
        try:
            with tempfile.TemporaryDirectory() as temporary:
                NS['STUDY_ROOT'] = Path(temporary)
                NS['CASES'], NS['N_RANGE'], NS['SEEDS'] = [case], [1], [7]
                result = NS['run_attempt'](case, 1, 7, 0, 'toy-test')
                # A zero-budget attempt scores initial models without updates.
                self.assertEqual(result['phases']['Bee']['epochs'], 0)
                self.assertEqual(result['phases']['Adam']['epochs'], 0)
                directory = Path(temporary)/'Depol/n1'
                for name in ('best.pt', 'best.json', 'seed7/result.json',
                             'seed7/trace.csv.gz', 'seed7/convergence.png'):
                    self.assertTrue((directory/name).is_file(), name)
                repeated = NS['run_attempt'](case, 1, 7, 0, 'toy-test')
                self.assertEqual(result, repeated)
                rows = NS['refresh_summary'](show=False)
                self.assertEqual(len(rows), 1)
                for name in ('thresholds.csv', 'Depol_threshold_vs_n.png', 'plots.html'):
                    self.assertTrue((Path(temporary)/name).is_file(), name)
        finally:
            NS.update(original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
