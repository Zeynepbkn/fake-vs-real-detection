from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cifake_baseline import launch, resnet


def build():
    model = resnet()
    return model, model.fc


if __name__ == '__main__':
    launch(Path(__file__).parent.resolve(), build)
