"""Execute the supplied notebook; production training requires explicit --run."""
from pathlib import Path
import argparse
import os
import re
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Start production training after restart.')
    options = parser.parse_args()
    directory = Path(__file__).resolve().parent
    # Isolate task caches/profiles instead of reading personal plotting/IPython config.
    for variable, folder in (('MPLCONFIGDIR', '.plot_cache'), ('IPYTHONDIR', '.ipython'),
                             ('JUPYTER_RUNTIME_DIR', '.jupyter_runtime'),
                             ('JUPYTER_CONFIG_DIR', '.jupyter_config'),
                             ('JUPYTER_DATA_DIR', '.jupyter_data')):
        path = directory / folder
        path.mkdir(exist_ok=True)
        os.environ[variable] = str(path)
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    notebook_path = directory / 'threshold_run.ipynb'
    notebook = nbformat.read(notebook_path, as_version=4)
    configuration = next(c for c in notebook.cells if 'configuration' in c.metadata.get('tags', []))
    configuration.source = re.sub(r'^RUN_TRAINING = (?:True|False)',
                                  f'RUN_TRAINING = {options.run}', configuration.source, flags=re.M)
    # Use only the kernel shipped with this explicitly selected Python runtime.
    specs = KernelSpecManager(kernel_dirs=[str(Path(sys.prefix) / 'share/jupyter/kernels')],
                              ensure_native_kernel=False)
    manager = KernelManager(kernel_name='python3', kernel_spec_manager=specs)
    client = NotebookClient(notebook, km=manager, timeout=None, record_timing=False,
                            resources={'metadata': {'path': str(directory)}})
    succeeded = False
    try:
        client.execute()
        succeeded = True
    except Exception as error:
        print(f'Notebook execution failed: {type(error).__name__}', file=sys.stderr)
        for cell in notebook.cells:
            if cell.cell_type == 'code':
                for output in cell.get('outputs', []):
                    if output.output_type == 'error':
                        print(f"Task error: {output.ename}: {output.evalue}", file=sys.stderr)
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
        # Saved notebooks remain safe to open/Run All for inspection.
        configuration.source = re.sub(r'^RUN_TRAINING = (?:True|False)',
                                      'RUN_TRAINING = False', configuration.source, flags=re.M)
        for cell in notebook.cells:
            cell.metadata.pop('execution', None)
            if cell.cell_type == 'code':
                cell.outputs = [output for output in cell.outputs if output.output_type != 'error']
        notebook.metadata.language_info = {'name': 'python'}
        nbformat.write(notebook, notebook_path)
    if succeeded:
        print('Notebook saved. ' + ('Study execution finished.' if options.run else 'Setup only; training stayed disabled.'))
    return 0 if succeeded else 1


if __name__ == '__main__':
    raise SystemExit(main())
