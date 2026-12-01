"""Reuse the project notebook imports, CI evaluator and lightweight exports."""

from pathlib import Path
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import re
import logging

# Use the numerical source frozen with this study.
REPO = Path(__file__).resolve().parent / '.source_snapshot/repository'
for folder in (REPO, REPO / 'utils'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

# Restrict plotting to task-local configuration and Matplotlib's bundled fonts.
# Seed a synthetic font cache BEFORE pyplot/font_manager can enumerate host fonts.
plot_cache = Path(os.environ.get('THRESHOLD_PLOT_CACHE', Path(__file__).resolve().parent / '.plot_cache/summary'))
plot_cache.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(plot_cache)
os.environ['MATPLOTLIBRC'] = str(plot_cache / 'matplotlibrc')
(plot_cache / 'matplotlibrc').write_text('font.family: DejaVu Sans\nmathtext.fontset: dejavusans\n')
import matplotlib
font_source = (Path(matplotlib.__file__).parent / 'font_manager.py').read_text()
cache_format = re.search(r'__version__\s*=\s*(\d+)', font_source)
if cache_format is None or int(cache_format.group(1)) != 330:
    raise RuntimeError('Use the supplied Matplotlib dependency pin for the isolated font setup.')
font_entries = [dict(__class__='FontEntry', fname=f'fonts/ttf/{filename}', name='DejaVu Sans',
                     style=style, variant='normal', weight=weight, stretch='normal', size='scalable')
                for filename, style, weight in [('DejaVuSans.ttf', 'normal', 400),
                    ('DejaVuSans-Bold.ttf', 'normal', 700), ('DejaVuSans-Oblique.ttf', 'oblique', 400),
                    ('DejaVuSans-BoldOblique.ttf', 'oblique', 700)]]
(plot_cache / 'fontlist-v330.json').write_text(json.dumps(dict(__class__='FontManager',
    _version=330, _FontManager__default_weight='normal', default_size=None,
    defaultFamily={'ttf': 'DejaVu Sans', 'afm': 'Helvetica'}, afmlist=[], ttflist=font_entries)))
import matplotlib.font_manager as font_manager
font_manager.fontManager = font_manager.json_load(plot_cache / 'fontlist-v330.json')
font_manager.findfont = font_manager.fontManager.findfont
font_manager.get_font_names = font_manager.fontManager.get_font_names
def bundled_fonts_only(fontpaths=None, fontext='ttf'):
    """Keep Matplotlib font lookup within its bundled TrueType fonts."""
    if fontext != 'ttf':
        return []
    return [str(Path(matplotlib.get_data_path()) / entry['fname'])
            for entry in font_entries]
font_manager.findSystemFonts = bundled_fonts_only
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
import torch
import matplotlib.pyplot as plt

# Direct module imports also work when optimizer has no __init__.py exports.
from models.nn_state import Model
from optimizer.factory import generateOptimizer
from optimizer.continuation_policy.grad_policy import GradPolicy
from optimizer.continuation_plots import draw_ci_vs_p, draw_p_vs_epoch
from utils.algebra import applyChannel_toPure
from utils.channels import getDepolKraus, getTwoPKraus, getIndepKraus, getGADKraus
from utils.entropies import coherentInformation


from utils.channels import getDephrasureKraus


def computeCI(model):
    """Return block CI in bits for a Model at its configured channel parameter.

    The scalar result retains its Torch graph to model parameters and to a
    scalar tensor p. Divide by problemConfig['n'] for bits per channel use.
    """
    config = model.problemConfig
    p, channel = config['p'], config['channelType']
    if channel == 'Depol':
        kraus = getDepolKraus(p)
    elif channel == 'TwoPauli':
        kraus = getTwoPKraus(p)
    elif channel == 'IndepXZ':
        kraus = getIndepKraus(p)
    elif channel == 'GAD':
        kraus = getGADKraus(config['N'], p)
    elif channel == 'Dephrasure':
        kraus = getDephrasureKraus(config['q'], p)
    else:
        raise ValueError(f'Unknown channel: {channel}')
    return coherentInformation(applyChannel_toPure(model.getState(), kraus, config['n']))

def atomic_json(path, value):
    """Atomically write JSON-compatible scalar records, rejecting nonfinite numbers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temporary, path)

def pack(model):
    """Return detached flat CPU parameters in Model.getParams() order."""
    return torch.cat([p.detach().cpu().reshape(-1) for p in model.getParams()]).clone()

def prune_population_history(optimizer):
    """Discard population-coordinate history while retaining live optimizer state."""
    # Numerical state (_sites, Adam moments, RNG) and policy summaries stay intact.
    # No plotter is attached while training, so it does not retain copies either.
    optimizer.history.clear()
    if hasattr(optimizer, 'refreshHistory'):
        optimizer.refreshHistory.clear()
    initial = getattr(optimizer, 'initialState', None)
    if initial is not None:
        optimizer.initialState = {k: v for k, v in initial.items()
                                  if isinstance(v, (int, float, str)) or v is None}

def save_trace(path, records):
    """Write scalar record dictionaries as a reproducible compressed CSV."""
    # Fixed field order and gzip timestamp make repeated identical traces identical.
    fields = ['phase', 'epoch', 'local_epoch', 'event', 'objective_version', 'p',
              'best_objective', 'dci_dp', 'objective', 'population_mean', 'population_std']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)
    temporary = path.with_name(path.name + '.tmp')
    compressed = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=compressed, mtime=0) as archive:
        archive.write(stream.getvalue().encode())
    temporary.write_bytes(compressed.getvalue())
    os.replace(temporary, path)

def read_trace(path):
    """Read a save_trace CSV, restoring numeric columns and missing values."""
    with gzip.open(path, 'rt', newline='') as stream:
        records = list(csv.DictReader(stream))
    for row in records:
        for key in ('epoch', 'local_epoch', 'objective_version'):
            row[key] = int(row[key])
        for key in ('p', 'best_objective', 'dci_dp', 'objective', 'population_mean', 'population_std'):
            row[key] = None if row[key] == '' else float(row[key])
    return records


def source_hashes():
    """Hash the frozen numerical source, runner, configuration and notebook code."""
    names = [
        'models/nn_state.py', 'utils/channels.py', 'utils/algebra.py',
        'utils/entropies.py', 'optimizer/factory.py', 'optimizer/optimizer.py',
        'optimizer/bee_optimizer.py', 'optimizer/adam_optimizer.py',
        'optimizer/adam_config.py', 'optimizer/continuation_policy/grad_policy.py',
        'optimizer/continuation_policy/policy.py', 'optimizer/continuation_plots.py',
        'opt_results/requirements-threshold.txt',
    ]
    hashes = {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest()
              for name in names}
    directory = Path(__file__).resolve().parent
    for name in ('study_functions.py', 'ci_worker.py', 'ci_study.py', 'ci_reporting.py',
                 'settings.json', 'prior_results.json', 'prior_rbm_verification.json',
                 'threshold_recovery_verified.json'):
        hashes[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    book = json.loads((directory / 'CI_run.ipynb').read_text())
    code = '\n'.join(''.join(cell['source']) for cell in book['cells']
                     if cell['cell_type'] == 'code'
                     and 'launch' not in cell.get('metadata', {}).get('tags', []))
    hashes['CI_run.ipynb code'] = hashlib.sha256(code.encode()).hexdigest()
    return hashes


def verify_sources():
    """Reject changed study inputs before resuming; return their fingerprint."""
    directory = Path(__file__).resolve().parent
    expected = json.loads((directory / 'source_manifest.json').read_text())
    actual = source_hashes()
    if actual != expected:
        raise RuntimeError('Study source or configuration changed; use a new study folder.')
    return hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
