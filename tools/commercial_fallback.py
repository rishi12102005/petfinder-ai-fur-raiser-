"""Fallback if the host rules that ImageNet-1K starting weights are not allowed (Kaggle FAQ 772118).

Writes a copy of the notebook whose MobileNetV3-Large student starts from random weights and
still learns from the two Apache-2.0 teachers. Nothing is trained here.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'notebooks' / 'petfinder_fundraising_model.ipynb'
TARGET = ROOT / 'data' / 'review' / 'fallback' / 'petfinder_fundraising_model_no_imagenet_start.ipynb'
OLD = "mobilenet_v3_large(weights='DEFAULT')"
NEW = 'mobilenet_v3_large(weights=None)'
DATA_OLD = "LOCAL_DATA = Path('../data')"


def main():
    text = SOURCE.read_text(encoding='utf-8')
    assert text.count(OLD) == 1, f'expected one starting-weights line, found {text.count(OLD)}'
    assert text.count(DATA_OLD) == 1, 'expected one local data line'
    # The copy sits deeper than notebooks/, so it needs the full path to the data.
    text = text.replace(OLD, NEW).replace(DATA_OLD, f"LOCAL_DATA = Path('{(ROOT / 'data').as_posix()}')")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(text, encoding='utf-8')
    print('wrote', TARGET.relative_to(ROOT).as_posix())


if __name__ == '__main__':
    main()
