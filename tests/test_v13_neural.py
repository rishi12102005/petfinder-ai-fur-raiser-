import pytest
torch = pytest.importorskip("torch")
from tools.v13_neural import Fusion, risk


def test_unavailable_modalities_cannot_change_risk():
    torch.manual_seed(13)
    model = Fusion([3], 2, [3, 4]).eval()
    args = (torch.tensor([[1], [0]]), torch.randn(2, 2),
            torch.tensor([[False, False], [True, False]]))
    text = torch.randn(2, 3)
    first = risk(model(*args, text, torch.randn(2, 4)))
    text[0] += 100
    second = risk(model(*args, text, torch.randn(2, 4)))
    torch.testing.assert_close(first, second)
    assert ((first >= 0) & (first <= 1)).all()
