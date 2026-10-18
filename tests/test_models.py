import torch
from saneclip.models import build_model


def _grads(ckpt: bool):
    torch.manual_seed(0)
    cfg = {"model": {"name": "ViT-B-16", "pretrained": None, "layernorm_only": True, "use_eraser": False,
                     "logit_scale": 10.0, "grad_checkpointing": ckpt}}
    m = build_model(cfg).train()
    torch.manual_seed(1)
    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([0.0, 1.0])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
    loss.backward()
    return loss.item(), {n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad}


def test_gradient_checkpointing_does_not_change_loss_or_gradients():
    l0, g0 = _grads(False)
    l1, g1 = _grads(True)
    assert abs(l0 - l1) < 1e-5
    assert g0.keys() == g1.keys() and len(g0) > 10
    nonzero = sum(float(g.abs().sum()) > 0 for g in g0.values())
    assert nonzero == len(g0)                      # every trainable LayerNorm / head parameter really receives a gradient
    for k in g0:
        assert torch.allclose(g0[k], g1[k], rtol=1e-3, atol=1e-5), k
