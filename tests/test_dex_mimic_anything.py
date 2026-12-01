import pytest
import torch

param = pytest.mark.parametrize

from dex_mimic_anything import DexMimicAnything

def test_dex_mimic_anything():
    model = DexMimicAnything()
    x = torch.randn(2, 16)
    out = model(x)
    assert out.shape == x.shape
