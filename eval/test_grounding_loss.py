"""Checks the binary loss used by eval/train_grounding.py. Run: .venv/bin/python eval/test_grounding_loss.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_grounding import binary_loss  # noqa: E402

SUP = 1  # index of "supported" in this toy head
favour_sup = torch.tensor([[-3.0, 4.0, -3.0]])
assert binary_loss(favour_sup, torch.tensor([1.0]), SUP).item() < 0.1
assert binary_loss(favour_sup, torch.tensor([0.0]), SUP).item() > 2
# Mass on contradiction or neutral both count as "not supported".
assert binary_loss(torch.tensor([[4.0, -3.0, -3.0]]), torch.tensor([0.0]), SUP).item() < 0.1
assert binary_loss(torch.tensor([[-3.0, -3.0, 4.0]]), torch.tensor([0.0]), SUP).item() < 0.1
print("ok")
