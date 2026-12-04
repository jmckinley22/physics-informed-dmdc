"""Package the current paper and versioned reproduction sources for Overleaf.

Run from any directory. Generated archives and staging folders stay under output/.
The archive omits data, previous drafts, cached notebook outputs, and build files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def export(destination: Path) -> Path:
    manuscript = (ROOT / 'report/dmdc_final_paper.tex').read_text()
    figures = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', manuscript)
    if len(figures) != len(set(figures)):
        raise ValueError('Duplicate figure assets in manuscript')
    contents = {'main.tex': manuscript.encode(),
                'coursework.sty': (ROOT / 'report/coursework.sty').read_bytes(),
                'references.bib': (ROOT / 'report/references.bib').read_bytes()}
    for name in figures:
        source = ROOT / 'report/figures' / name
        if source.parent != ROOT / 'report/figures':
            raise ValueError('Expected a figure directly inside report/figures')
        contents[f'figures/{name}'] = source.read_bytes()

    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    source_names = [name for name in tracked if name in ('pyproject.toml', 'requirements.txt')
                    or name.startswith(('src/', 'experiments/', 'tests/', 'notebooks/', 'configs/', 'research/'))]
    # Fail instead of silently exporting an incomplete study before new files are staged.
    for required in ('src/structural_mismatch.py', 'experiments/structural_mismatch.py',
                     'notebooks/structural_mismatch.ipynb', 'notebooks/research_reproduction.ipynb',
                     'configs/drag_factorial.json', 'experiments/drag_factorial.py'):
        if required not in source_names:
            raise ValueError(f'Stage the intended reproduction source first: {required}')
    for name in source_names:
        data = (ROOT / name).read_bytes()
        if name.endswith('.ipynb'):
            notebook = json.loads(data)
            for cell in notebook['cells']:
                if cell['cell_type'] == 'code':
                    cell['execution_count'] = None
                    cell['outputs'] = []
                    if 'report/dmdc_final_paper.tex' in ''.join(cell['source']):
                        cell['source'] = [
                            'import shutil\n',
                            'subprocess.run([sys.executable, "experiments/render_manuscript_figures.py", "--results", "results", "--output", "../figures"], cwd=ROOT, check=True)\n',
                            'if shutil.which("latexmk"):\n',
                            '    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-outdir=build", "main.tex"], cwd=ROOT.parent, check=True)\n',
                            'else:\n',
                            '    print("Figures ready. Compile main.tex in Overleaf.")\n']
            data = (json.dumps(notebook, ensure_ascii=False, indent=1) + '\n').encode()
        contents[f'reproduction/{name}'] = data
    contents['reproduction/web/public/THIRD_PARTY_NOTICES.txt'] = (
        ROOT / 'web/public/THIRD_PARTY_NOTICES.txt'
    ).read_bytes()
    contents['README_OVERLEAF.md'] = f'''# Overleaf handoff

Jackson McKinley and Grant Lawley — Mathematical Methods for Engineers

Upload this ZIP as a new Overleaf project. Set `main.tex` as the main document
and use pdfLaTeX. The APA bibliography is built with Biber from references.bib.
All {len(figures)} referenced figures are included, with relative paths.

Overleaf compiles the paper. Run Python locally using `reproduction/README.md`.
The notebooks contain no saved outputs. Raw trajectories, generated metric
tables, PDFs, build intermediates, environments, Git metadata, and earlier
versions are omitted. `MANIFEST.sha256` records the included source files.

Static manuscript tables and numerical prose must be reviewed if experiments
or configurations change. The mismatch study uses ten independent collections
per drag condition with fresh seed 96000; pilot runs are not part of its results.
Its empirical horizons are not safety guarantees, and it establishes no control
benefit from horizon-based model selection. Original noise/sample-size studies
retain their fixed-collection interpretation.
'''.encode()
    contents['reproduction/README.md'] = '''# Reproduce the paper

Run locally from this reproduction/ directory, using Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python experiments/reproduce_paper.py --output results/dmdc_reproduction
python experiments/physics_informed_comparison.py --output results/physics_informed --seeds 10
python experiments/physics_informed_robustness.py --data results/physics_informed --output results/physics_informed
python experiments/finalize_physics_study.py
python experiments/disturbance_robustness.py --output results/disturbance_extension --measurement-replicates 10
python experiments/structural_mismatch.py --output results/structural_mismatch/study --repeats 10 --base-seed 96000
study_dir=$(python experiments/drag_factorial.py | tail -n 1)
python experiments/render_model_suitability.py "$study_dir/summary.json" --manuscript ../figures --web "$study_dir/export"
python experiments/render_manuscript_figures.py --results results --output ../figures
python -m pytest
```

Alternatively register the active environment with
`python -m ipykernel install --user --name dmdc-control`, then run notebooks
`final_reproduction.ipynb`, `disturbance_robustness.ipynb`, and
`structural_mismatch.ipynb` in that order. The final paper-build cells are
adapted to this archive layout. Experiment outputs regenerate under results/.

From the archive root, compile with:
`latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex`.
Or upload refreshed figures to Overleaf and compile there. Review static
LaTeX tables and prose when results change. The export command itself is for
the original Git checkout, where report/ and versioned source lists exist.
'''.encode()
    contents['MANIFEST.sha256'] = ''.join(
        f'{hashlib.sha256(data).hexdigest()}  {name}\n'
        for name, data in sorted(contents.items())).encode()
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED, compresslevel=8) as archive:
        for name, data in sorted(contents.items()):
            archive.writestr(name, data)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise ValueError('Archive integrity check failed')
    print(f'Exported {len(contents)} files and {len(figures)} figures to {destination}')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'output/overleaf_export.zip')
    export(parser.parse_args().output)
