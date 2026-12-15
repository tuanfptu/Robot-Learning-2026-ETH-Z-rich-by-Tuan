import numpy as np
import torch


def test_bc_fits_training_data(mod):
    obs, acts = mod.collect_expert_demos(3)
    pol = mod.train_bc(obs, acts, epochs=100)
    with torch.no_grad():
        mse = ((pol(torch.as_tensor(obs)) - torch.as_tensor(acts)) ** 2).mean().item()
    assert mse < 1e-2, "BC phải khớp tốt dữ liệu huấn luyện"


def test_bc_suffers_from_covariate_shift(mod):
    obs, acts = mod.collect_expert_demos(3)
    pol = mod.train_bc(obs, acts)
    assert mod.success_rate(mod.expert) == 1.0
    assert mod.success_rate(pol.act) < 0.4, "BC trên demo sạch nên thất bại khi có nhiễu"


def test_dagger_fixes_it(mod):
    _, hist = mod.dagger(iterations=3)
    assert len(hist) == 4
    assert hist[-1] >= 0.9


def test_mse_averages_modes(mod):
    obs, acts = mod.bimodal_dataset()
    assert np.abs(acts).mean() > 0.9
    assert mod.mse_prediction_on_bimodal() < 0.3
