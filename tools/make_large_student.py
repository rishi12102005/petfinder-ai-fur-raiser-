"""Create an isolated MobileNetV3-Large challenger notebook from the canonical recipe."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / 'notebooks/petfinder_fundraising_model.ipynb'
target = ROOT / 'data/review/improve4/challenger.ipynb'
book = json.loads(source.read_text(encoding='utf-8'))
cell = book['cells'][21]
text = ''.join(cell['source'])
replacements = {
    'from torchvision.models import mobilenet_v3_small': 'from torchvision.models import mobilenet_v3_large',
    "mobilenet_v3_small(weights='DEFAULT').features": "mobilenet_v3_large(weights='DEFAULT').features",
    'nn.Linear(576, 1 + RISK_OUT)': 'nn.Linear(960, 1 + RISK_OUT)',
}
for old, new in replacements.items():
    assert text.count(old) == 1, old
    text = text.replace(old, new)
cell['source'] = text.splitlines(keepends=True)
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding='utf-8')
print(target)
