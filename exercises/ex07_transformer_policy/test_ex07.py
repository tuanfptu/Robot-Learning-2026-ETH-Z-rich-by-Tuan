import numpy as np
import pytest
import torch
import torch.nn.functional as F


def test_causal_mask(mod):
    m = mod.causal_mask(3)
    assert m.dtype == torch.bool
    assert m.tolist() == [[True, False, False], [True, True, False], [True, True, True]]


def test_attention_matches_pytorch(mod):
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 2, 6, 8, 16).unbind(0)
    out, w = mod.attention(q, k, v)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5)
    assert torch.allclose(w.sum(-1), torch.ones(2, 6, 8))
    out_c, w_c = mod.attention(q, k, v, mod.causal_mask(8))
    assert torch.allclose(out_c, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)
    assert torch.all(w_c[..., 0, 1:] == 0)  # token đầu chỉ nhìn chính nó


def test_mhsa_causal_no_future_leak(mod):
    torch.manual_seed(0)
    attn = mod.MultiHeadSelfAttention(32, 4)
    x = torch.randn(1, 5, 32)
    y1 = attn(x, mod.causal_mask(5))
    x2 = x.clone()
    x2[0, -1] += 10.0  # đổi token cuối
    y2 = attn(x2, mod.causal_mask(5))
    assert torch.allclose(y1[0, :4], y2[0, :4], atol=1e-5)  # các vị trí trước không đổi
    assert y1.shape == (1, 5, 32)


def test_tokenizer_roundtrip(mod):
    acts = np.random.default_rng(0).uniform(-2, 3, size=(5000, 3))
    tok = mod.UniformActionTokenizer(256).fit(acts)
    t = tok.encode(acts)
    assert t.dtype == np.int64 and t.min() >= 0 and t.max() <= 255
    half_bin = (tok.high - tok.low) / 512
    err = np.abs(tok.decode(t) - np.clip(acts, tok.low, tok.high))
    assert np.all(err <= half_bin + 1e-9)
    assert tok.encode(np.array([[1e6, -1e6, 0.0]]))[0, :2].tolist() == [255, 0]  # ngoại lai bị kẹp


def test_temporal_ensemble(mod):
    preds = [np.array([1.0, 0.0]), np.array([0.0, 0.0])]
    out = mod.temporal_ensemble(preds, m=np.log(2))  # trọng số 1, 0.5 -> chuẩn hóa 2/3, 1/3
    assert np.allclose(out, [2 / 3, 0.0])
    assert np.allclose(mod.temporal_ensemble([np.ones(2) * 5], m=0.1), [5, 5])


def test_chunk_transformer_learns_and_ensemble_is_smooth(mod):
    model, losses = mod.train_chunk_model(steps=800)
    assert model(torch.zeros(3, 4)).shape == (3, model.H, 2)
    assert np.mean(losses[-50:]) < 0.3 * np.mean(losses[:50])
    _, jerk_step = mod.rollout(model, mode="step", obs_noise=0.05)
    _, jerk_ens = mod.rollout(model, mode="ensemble", obs_noise=0.05)
    assert jerk_ens < jerk_step
