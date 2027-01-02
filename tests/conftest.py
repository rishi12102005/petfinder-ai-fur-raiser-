"""The competition data and local research outputs are never published, so tests that need them are skipped without them."""
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / 'data'
HAVE_RAW = (DATA / 'petfinder-adoption-prediction/train/train.csv').exists()
# These import research tools that read private files as soon as they load.
collect_ignore = [] if (DATA / 'review/v6_sources').exists() else [
    'test_v6_train.py', 'test_v7.py', 'test_v8.py', 'test_v8_boundary.py']
NEEDS_RAW = {'test_freeze', 'test_csv_to_prospective_freeze_and_evaluate'}


def pytest_collection_modifyitems(items):
    if not HAVE_RAW:
        for item in items:
            if item.name in NEEDS_RAW:
                item.add_marker(pytest.mark.skip(reason='needs the competition data'))
