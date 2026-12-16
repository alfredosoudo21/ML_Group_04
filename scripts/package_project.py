"""Build and verify Group_04_notebook.zip, the final course delivery, from an explicit
allow-list.

Run from the repository root after executing the four notebooks from top to bottom:
    python scripts/package_project.py
"""

# Import the libraries used to check the files and build the ZIP
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

# Add the project folder to the path, so Python finds src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.final_forest import SELECTED_FILE  # noqa: E402

# List the notebooks and identify the selected submission
NOTEBOOKS = ['notebooks/01_data_exploration.ipynb',
             'notebooks/02_client_data_integration.ipynb',
             'notebooks/03_temporal_baseline_experiments.ipynb',
             'notebooks/04_model_comparison.ipynb']
SELECTED_CSV = f'outputs/notebook04/{SELECTED_FILE}'

# Kaggle submission 59252452
SELECTED_SHA256 = '9fcbbf6d826ce855646c1deb060a0c424580b9b05dd81ea0f73053d5fb3377a6'

HOMEWORK_ONLY = {'build_homework_report.py',
                 'verify_homework.py',
                 'package_homework.py'}


# Identify the exact content of a file
def sha256(data):
    """
    sha256:
    -------
        It calculates the SHA-256 digest of the data

    Args:
    -----
        data: content of the file in bytes

    Returns:
    --------
        Digest as text
    """
    return hashlib.sha256(data).hexdigest()


# Stop the delivery if a notebook was not run correctly
def check_notebook(name):
    """
    check_notebook:
    ---------------
        It confirms that every code cell ran once, in order, without an error output

    Args:
    -----
        name: path of the notebook
    """
    # Read the code cells and confirm their execution order
    cells = json.loads((ROOT / name).read_text(encoding='utf-8'))['cells']
    code = [cell for cell in cells if cell['cell_type'] == 'code']
    counts = [cell.get('execution_count') for cell in code]
    assert counts == list(range(1, len(code) + 1)), \
        f'{name}: run it from top to bottom before packaging'

    # Look for error messages in the saved outputs
    errors = [output
              for cell in code
              for output in cell.get('outputs', [])
              if output.get('output_type') == 'error']
    assert not errors, f'{name}: contains an error output'


# Build the ZIP only after every check
def main():
    """
    main:
    -----
        It checks the notebooks and the submission, creates the ZIP and verifies its
        content
    """
    # Check the notebooks and the selected submission before adding any file
    for name in NOTEBOOKS:
        check_notebook(name)
    assert sha256((ROOT / SELECTED_CSV).read_bytes()) == SELECTED_SHA256, (
        'The selected CSV differs from submission 59252452; run python -m '
        'src.final_forest'
    )

    # List every file of the delivery, without the scripts used only for the homework
    scripts = sorted(f'scripts/{path.name}'
                     for path in (ROOT / 'scripts').glob('*.py')
                     if path.name not in HOMEWORK_ONLY)
    files = ['README.md',
             'requirements-final.txt',
             'src/__init__.py',
             'src/history_cleaning.py',
             'src/final_forest.py',
             'data/train.csv',
             'data/test.csv',
             'data/clientes.csv',
             'data/sample_submission.csv',
             *NOTEBOOKS,
             *scripts,
             SELECTED_CSV]

    # Read the files and record the digest of each one
    blobs = {name: (ROOT / name).read_bytes() for name in files}
    manifest = {'purpose': 'Machine Learning project, Group 04: executed notebooks, '
                           'code, data and selected submission',
                'selected_submission': {'file': SELECTED_CSV,
                                        'kaggle_submission': '59252452',
                                        'public_f1': 0.81067},
                'sha256': {name: sha256(data) for name, data in blobs.items()}}

    # Write the files and the manifest in the ZIP
    target = ROOT / 'Group_04_notebook.zip'
    with ZipFile(target, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in blobs.items():
            archive.writestr(name, data)
        archive.writestr('delivery_manifest.json', json.dumps(manifest, indent=2))

    # Open the ZIP again and confirm that every file is complete
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(files) | {'delivery_manifest.json'}
        for name, expected in manifest['sha256'].items():
            assert sha256(archive.read(name)) == expected
    print(f'Verified delivery ZIP: {target} ({target.stat().st_size:,} bytes, '
          f'{len(files)} files)')


# Run the script only when it is called directly
if __name__ == '__main__':
    main()
