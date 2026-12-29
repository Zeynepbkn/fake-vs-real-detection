from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cifake_baseline import launch


def build():
    from transformers import Dinov2ForImageClassification
    model = Dinov2ForImageClassification.from_pretrained(
        str(ROOT / 'local/model'), local_files_only=True, num_labels=2)
    model.dinov2.requires_grad_(False)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 4098
    return model, model.classifier


if __name__ == '__main__':
    launch(Path(__file__).parent.resolve(), build)
