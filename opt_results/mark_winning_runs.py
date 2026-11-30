"""Mark the saved winning seed/run per channel setting and n after study completion."""
from pathlib import Path
import argparse
import html
import json
import os
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    options = parser.parse_args()
    root = Path(__file__).resolve().parent/'runs/thresholds_v1'
    status = root/'plot_markers_status.json'
    def record(**value):
        temporary = status.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2)+'\n')
        os.replace(temporary, status)
    try:
        if options.wait:
            record(state='queued', action='Mark highest-threshold saved runs with stars after completion.')
            while True:
                log = root/'launcher.log'
                text = log.read_text() if log.exists() else ''
                if 'Notebook saved. Study execution finished.' in text:
                    break  # The final notebook refresh can no longer overwrite the gallery.
                if 'Notebook execution failed:' in text:
                    record(state='not_applied', reason='study_execution_failed')
                    return 1
                time.sleep(30)
        manifest = json.loads((root/'study.json').read_text())['configuration']
        gallery = root/'plots.html'
        page = gallery.read_text()
        for case in manifest['cases']:
            for n in manifest['n_range']:
                saved = root/case['key']/f'n{n}'/'best.json'
                if not saved.exists():
                    continue
                winner = json.loads(saved.read_text())
                prefix = html.escape(f"{case['key']}, n={n}, seed={winner['seed']};")
                page = page.replace('<details><summary>'+prefix,
                    '<details class="winning-run"><summary><span title="Highest saved threshold">★</span> '+prefix, 1)
        if 'id="winner-legend"' not in page:
            page = page.replace('</style>', '.winning-run{border-left:4px solid #bd8b00;padding-left:1em}</style>', 1)
            page = page.replace('<h1>Recorded convergence plots</h1>',
                '<h1>Recorded convergence plots</h1><p id="winner-legend">'
                '<strong>★</strong> marks the saved winning run across seeds for each channel setting and n. '
                'The checkpoint ranking uses the highest positive-CI noise parameter, then CI to break ties.</p>', 1)
        temporary = gallery.with_suffix('.tmp')
        temporary.write_text(page)
        os.replace(temporary, gallery)
        record(state='applied', starred_runs=page.count('title="Highest saved threshold"'))
        return 0
    except Exception as error:
        record(state='failed', error_type=type(error).__name__)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
