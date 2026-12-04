"""FF model/config integration; run from the repository root with unittest."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn


class FFModelTests(unittest.TestCase):
    """Check the user's layer config through state generation and optimizers."""

    @classmethod
    def setUpClass(cls):
        """Import only task models/helpers; force CPU for these small tests."""
        cls.cpu_only = patch('torch.cuda.is_available', return_value=False)
        cls.cpu_only.start()
        from models.nn_state import Model
        from optimizer import generateOptimizer
        from utils.channels import getChannelKraus, getGADKraus
        from utils.entropies import ci_rate
        from utils.ff_state import Cosine, make_ff

        cls.Model = Model
        cls.generate = staticmethod(generateOptimizer)
        cls.get_kraus = staticmethod(getChannelKraus)
        cls.gad_kraus = staticmethod(getGADKraus)
        cls.ci_rate = staticmethod(ci_rate)
        cls.Cosine = Cosine
        cls.make_ff = staticmethod(make_ff)
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        """Remove the CPU-only test override."""
        cls.cpu_only.stop()

    def config(self):
        """Return the requested GAD example with Python activation classes."""
        return {
            'n': 2,
            'm': 3,
            'dA': 2,
            'dR': 2,
            'basisType': 'raw',
            'encoding': 'bitstring',
            'channelType': 'GAD',
            'N': 0.3,
            'p': 0.4,
            'kraus_at_p': self.gad_kraus,
            'modelType': 'FF',
            'objective_units': 'bits/use',
            'modelSpec': {
                'hidden_layers': [
                    (6, self.Cosine),
                    (6, nn.Tanh),
                    (6, nn.Tanh),
                    (6, nn.Tanh),
                ],
                'readout': 'polar',
                'seed': 7,
            },
        }

    def test_classes_and_json_names_build_the_same_state(self):
        """Preserve the caller's config and serialize a reconstructable model."""
        config = self.config()
        model = self.Model(config)
        self.assertIs(config['modelSpec']['hidden_layers'][0][1], self.Cosine)
        self.assertIs(config['kraus_at_p'], self.gad_kraus)
        saved_config = json.loads(json.dumps(model.getConfig()))
        restored = self.Model(saved_config)
        torch.testing.assert_close(model.getState(), restored.getState())
        self.assertEqual(tuple(model.getState().shape), (8, 4))
        self.assertEqual(model.num_parameters, 176)
        self.assertIs(model.problemConfig['kraus_at_p'], self.gad_kraus)
        self.assertEqual(saved_config['kraus_at_p'], 'getGADKraus')
        self.assertAlmostEqual(
            float(torch.linalg.vector_norm(model.getState())), 1.0
        )
        self.assertTrue(
            all(
                parameter.is_floating_point() for parameter in model.getParams()
            )
        )
        torch.testing.assert_close(
            self.get_kraus(model.problemConfig), self.gad_kraus(0.3, 0.4)
        )

    def test_parameter_references_and_checkpoint_loading(self):
        """Flat setters affect the network and save no Python activation objects."""
        model = self.Model(self.config())
        references = list(model.getParams())
        flat = torch.cat(
            [parameter.detach().flatten() for parameter in references]
        )
        model.shiftParam(torch.full_like(flat, 0.01))
        self.assertEqual(
            [id(p) for p in model.model.parameters()],
            [id(p) for p in references],
        )
        torch.testing.assert_close(
            torch.cat([p.flatten() for p in references]), flat + 0.01
        )
        model.setParams(flat)
        with tempfile.TemporaryDirectory(prefix='ff_checkpoint_') as temporary:
            path = Path(temporary) / 'best_model.pt'
            torch.save(
                {'problemConfig': model.getConfig(), 'parameters': flat}, path
            )
            saved = torch.load(path, map_location='cpu', weights_only=True)
            restored = self.Model(saved['problemConfig'])
            restored.setParams(saved['parameters'])
            torch.testing.assert_close(restored.getState(), model.getState())

    def test_other_readouts_and_existing_state_structures(self):
        """Keep Cartesian, symmetric and Schmidt FF construction working."""
        for basis, readout, m, n in [
            ('raw', 'cartesian', 3, 2),
            ('symmetric', 'polar', 1, 2),
            ('schmidt', 'log-real', 2, 2),
        ]:
            with self.subTest(basis=basis):
                config = self.config()
                config.update(basisType=basis, m=m, n=n)
                config['modelSpec']['readout'] = readout
                state = self.Model(config).getState()
                self.assertEqual(tuple(state.shape), (2**m, 2**n))
                self.assertAlmostEqual(
                    float(torch.linalg.vector_norm(state)), 1.0
                )
                if basis == 'schmidt':
                    torch.testing.assert_close(
                        state, torch.diag(torch.diagonal(state))
                    )
        # The direct helper retains its existing custom-factory contract.
        network = self.make_ff(5, [(3, lambda: nn.Tanh())], seed=7)
        self.assertIsInstance(network[1], nn.Tanh)

    def test_invalid_activation_and_width_fail_at_construction(self):
        """Catch unusable layer definitions before a long optimization starts."""
        for layers in ([(6, 'UnknownActivation')], [(0, 'Cosine')]):
            config = self.config()
            config['modelSpec']['hidden_layers'] = layers
            with self.assertRaises(ValueError):
                self.Model(config)

    def test_all_optimizers_use_the_same_ff_interface_and_p_gradient(self):
        """Run real CI updates through the unchanged Adam, Bee and PSO wrappers."""
        settings = [
            {'optimizerType': 'Adam', 'lr': 0.001},
            {
                'optimizerType': 'Bee',
                'n_sites': 2,
                'n_elite_sites': 1,
                'n_scouts': 2,
                'n_foragers_site': 2,
                'n_foragers_elite': 2,
                'min_param_value': -2.0,
                'max_param_value': 2.0,
                'seed': 7,
            },
            {
                'optimizerType': 'PSO',
                'num_particles': 3,
                'init_spread': 0.1,
                'min_param_value': -2.0,
                'max_param_value': 2.0,
                'seed': 7,
            },
        ]
        for settings_for_optimizer in settings:
            with self.subTest(
                optimizer=settings_for_optimizer['optimizerType']
            ):
                model = self.Model(self.config())
                optimizer = self.generate(
                    model, settings_for_optimizer, objective=self.ci_rate
                )
                optimizer.train(2, showProgress=False)
                self.assertEqual(len(optimizer.history), 2)
                self.assertTrue(
                    torch.isfinite(torch.tensor(optimizer.getPGradient()))
                )
                probe = optimizer.getBestModel()
                p = probe.problemConfig['p']
                probe.problemConfig['p'] = p + 1e-5
                above = float(self.ci_rate(probe))
                probe.problemConfig['p'] = p - 1e-5
                below = float(self.ci_rate(probe))
                self.assertAlmostEqual(
                    optimizer.getPGradient(), (above - below) / 2e-5, delta=1e-6
                )


if __name__ == '__main__':
    unittest.main()
