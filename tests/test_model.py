import torch

from src.model import DynamicsMLP, LinearDynamics, Normalizer


def test_normalizer_round_trip():
    data = torch.randn(100, 4) * torch.tensor([1.0, 10.0, 0.1, 5.0]) + 3.0
    norm = Normalizer(4)
    norm.fit(data)
    z = norm.normalize(data)
    torch.testing.assert_close(z.mean(0), torch.zeros(4), atol=1e-5, rtol=0)
    torch.testing.assert_close(z.std(0), torch.ones(4), atol=1e-5, rtol=0)
    torch.testing.assert_close(norm.denormalize(z), data)


def test_mlp_output_shape():
    model = DynamicsMLP(hidden_size=16, num_layers=2)
    out = model(torch.randn(7, 6), torch.randn(7, 2))
    assert out.shape == (7, 6)


def test_mlp_is_translation_invariant():
    """Shifting the start position should shift the prediction by exactly the same amount."""
    torch.manual_seed(0)
    model = DynamicsMLP(hidden_size=16, num_layers=2)
    x, u = torch.randn(5, 6), torch.randn(5, 2)
    shift = torch.tensor([100.0, -50.0, 0, 0, 0, 0])
    torch.testing.assert_close(model(x + shift, u), model(x, u) + shift)


def test_linear_baseline_recovers_linear_system():
    torch.manual_seed(0)
    W_true = torch.randn(9, 6) * 0.1
    X, U = torch.randn(500, 6), torch.randn(500, 2)
    Y = X + torch.cat([X, U, torch.ones(500, 1)], -1) @ W_true
    model = LinearDynamics().fit(X, U, Y)
    torch.testing.assert_close(model.W, W_true, atol=1e-4, rtol=0)


def test_context_model_uses_context():
    torch.manual_seed(0)
    model = DynamicsMLP(hidden_size=16, num_layers=2, context_dim=2)
    x, u = torch.randn(3, 6), torch.randn(3, 2)
    out_a = model(x, u, torch.zeros(3, 2))
    out_b = model(x, u, torch.ones(3, 2))
    assert out_a.shape == (3, 6) and not torch.allclose(out_a, out_b)


def test_model_without_context_ignores_it():
    model = DynamicsMLP(hidden_size=16, num_layers=2)
    x, u = torch.randn(3, 6), torch.randn(3, 2)
    torch.testing.assert_close(model(x, u, torch.ones(3, 2)), model(x, u))


def test_history_model_shapes_and_translation_invariance():
    from src.model import HistoryDynamics

    torch.manual_seed(0)
    model = HistoryDynamics(history_len=5, latent_dim=3, hidden_size=16, num_layers=2)
    hist_S, hist_A = torch.randn(4, 6, 6), torch.randn(4, 5, 2)
    ctx = model.make_context(hist_S, hist_A)
    assert ctx.shape == (4, 3)
    x, u = torch.randn(4, 6), torch.randn(4, 2)
    assert model(x, u, ctx).shape == (4, 6)
    # shifting the positions in the history must not change the context
    shift = torch.tensor([100.0, -50.0, 0, 0, 0, 0])
    torch.testing.assert_close(model.make_context(hist_S + shift, hist_A), ctx)


def test_build_model_linear_round_trip():
    from src.model import build_model

    torch.manual_seed(0)
    X, U = torch.randn(50, 6), torch.randn(50, 2)
    m = LinearDynamics().fit(X, U, X + 0.1 * torch.randn(50, 6))
    m2 = build_model({"model_type": "linear"})
    m2.load_state_dict(m.state_dict())
    torch.testing.assert_close(m2(X, U), m(X, U))
