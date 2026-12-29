from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cifake_baseline import launch, resnet


def build():
    model = resnet()
    from torch import nn
    from torchvision.ops import SqueezeExcitation
    for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
        for block in stage:
            channels = block.bn3.num_features
            block.bn3 = nn.Sequential(block.bn3, SqueezeExcitation(channels, channels // 16))
    return model, model.fc


if __name__ == '__main__':
    launch(Path(__file__).parent.resolve(), build)
