"""Unit test suite for the 4D cardiovascular fluid physics engine.

Verifies:
1. Non-dimensional scaling round-trip consistency.
2. Carreau-Yasuda non-Newtonian asymptotic rheology behavior.
3. Circular Fourier time embedding exact periodicity across cardiac cycles.
4. Analytical Poiseuille flow residual verification (exact Navier-Stokes solution).
5. GPU tensor execution on CUDA device.
"""

import math
import pytest
import torch
import numpy as np

from src.physics import (
    DimensionalScales,
    NonDimensionalScaler,
    NewtonianRheology,
    CarreauYasudaRheology,
    compute_shear_rate,
    CircularFourierTimeEmbedding,
    compute_navier_stokes_residuals,
    compute_total_energy_head,
    compute_viscous_dissipation_rate,
)


class TestNonDimensionalScaling:
    def test_round_trip_conversion(self):
        scales = DimensionalScales.for_anatomy("aorta")
        scaler = NonDimensionalScaler(scales)

        # Create physical tensors
        x = torch.tensor([0.010, -0.015, 0.020], dtype=torch.float32)
        y = torch.tensor([0.005, 0.000, -0.005], dtype=torch.float32)
        z = torch.tensor([0.050, 0.080, 0.120], dtype=torch.float32)
        t = torch.tensor([0.100, 0.400, 0.800], dtype=torch.float32)

        x_hat, y_hat, z_hat, t_hat = scaler.to_dimensionless_coords(x, y, z, t)
        x_rec, y_rec, z_rec, t_rec = scaler.to_dimensional_coords(x_hat, y_hat, z_hat, t_hat)

        torch.testing.assert_close(x, x_rec, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(y, y_rec, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(z, z_rec, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(t, t_rec, rtol=1e-5, atol=1e-6)

    def test_reynolds_and_womersley_numbers(self):
        aorta_scales = DimensionalScales.for_anatomy("aorta")
        assert 1000.0 < aorta_scales.reynolds_number < 8000.0
        assert 5.0 < aorta_scales.womersley_number < 25.0

        coronary_scales = DimensionalScales.for_anatomy("coronary")
        assert 50.0 < coronary_scales.reynolds_number < 600.0
        assert 1.0 < coronary_scales.womersley_number < 5.0


class TestRheology:
    def test_carreau_yasuda_limits(self):
        rheo = CarreauYasudaRheology(
            mu0=0.0560,
            mu_inf=0.00345,
            lambda_time=3.313,
            a=2.0,
            n=0.3568,
        )

        # At zero shear rate, viscosity should equal mu0
        zero_shear = torch.tensor([0.0], dtype=torch.float32)
        mu_zero = rheo.dynamic_viscosity(zero_shear)
        torch.testing.assert_close(mu_zero, torch.tensor([0.0560]), rtol=1e-4, atol=1e-4)

        # At very high shear rate (> 1000 s^-1), viscosity approaches mu_inf
        high_shear = torch.tensor([10000.0], dtype=torch.float32)
        mu_inf = rheo.dynamic_viscosity(high_shear)
        assert abs(mu_inf.item() - 0.00345) < 0.001

    def test_shear_rate_gradient_stability(self):
        # Verify no NaN gradients when shear rate is exactly zero
        coords = torch.zeros((10, 4), requires_grad=True)
        # Uniform zero velocity field
        u = coords[:, 0:1] * 0.0
        v = coords[:, 1:2] * 0.0
        w = coords[:, 2:3] * 0.0

        grad_u = torch.autograd.grad(u, coords, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        grad_v = torch.autograd.grad(v, coords, grad_outputs=torch.ones_like(v), create_graph=True)[0]
        grad_w = torch.autograd.grad(w, coords, grad_outputs=torch.ones_like(w), create_graph=True)[0]

        gamma_dot = compute_shear_rate(
            grad_u[:, 0:1], grad_u[:, 1:2], grad_u[:, 2:3],
            grad_v[:, 0:1], grad_v[:, 1:2], grad_v[:, 2:3],
            grad_w[:, 0:1], grad_w[:, 1:2], grad_w[:, 2:3],
        )
        assert not torch.isnan(gamma_dot).any()


class TestTimeEmbedding:
    def test_circular_periodicity(self):
        period = 0.85
        embed = CircularFourierTimeEmbedding(num_harmonics=4, period=period)

        t_start = torch.tensor([[0.0]], dtype=torch.float32)
        t_end = torch.tensor([[period]], dtype=torch.float32)

        feat_start = embed(t_start)
        feat_end = embed(t_end)

        # End of cardiac cycle must match onset identically
        torch.testing.assert_close(feat_start, feat_end, rtol=1e-5, atol=1e-5)


class TestNavierStokesPoiseuilleAnalytical:
    """Verifies that an exact Poiseuille solution produces machine-zero residuals."""

    def test_analytical_poiseuille_residual(self):
        # Cylinder parameters
        R = 0.010       # 10 mm radius
        L = 0.100       # 100 mm length
        mu = 0.0035     # 3.5 cP
        rho = 1060.0    # blood density
        w_max = 1.0     # 1.0 m/s peak centerline velocity

        # Pressure gradient for steady laminar Poiseuille: dp/dz = -4 * mu * w_max / R^2
        dp_dz = -4.0 * mu * w_max / (R ** 2)
        p0 = 13332.0    # 100 mmHg reference pressure at inlet

        # Collocation points inside the cylinder
        np.random.seed(42)
        r_vals = np.random.uniform(0.0, 0.9 * R, size=(100, 1))
        theta_vals = np.random.uniform(0.0, 2.0 * np.pi, size=(100, 1))
        z_vals = np.random.uniform(0.0, L, size=(100, 1))
        t_vals = np.random.uniform(0.0, 1.0, size=(100, 1))

        x_vals = r_vals * np.cos(theta_vals)
        y_vals = r_vals * np.sin(theta_vals)

        coords_np = np.hstack([x_vals, y_vals, z_vals, t_vals])
        coords = torch.tensor(coords_np, dtype=torch.float32, requires_grad=True)

        # Evaluate exact velocity and pressure fields
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        z = coords[:, 2:3]

        r_sq = x ** 2 + y ** 2
        u = torch.zeros_like(x)
        v = torch.zeros_like(y)
        w = w_max * (1.0 - r_sq / (R ** 2))
        p = p0 + dp_dz * z

        fields = torch.cat([u, v, w, p], dim=-1)

        rheology = NewtonianRheology(mu0=mu)
        res = compute_navier_stokes_residuals(
            coords=coords,
            fields=fields,
            rho=rho,
            rheology=rheology,
            create_graph=False,
        )

        metrics = res.to_metrics_dict()

        # Continuity and momentum residuals must be within floating-point tolerance (< 1e-4)
        assert metrics["res_continuity_rmse"] < 1e-4
        assert metrics["res_momentum_total_rmse"] < 1e-3


class TestEnergyFlux:
    def test_energy_head(self):
        p = torch.tensor([[10000.0]], dtype=torch.float32)
        u = torch.tensor([[1.0]], dtype=torch.float32)
        v = torch.tensor([[0.0]], dtype=torch.float32)
        w = torch.tensor([[0.0]], dtype=torch.float32)
        rho = 1000.0

        H = compute_total_energy_head(p, u, v, w, rho=rho)
        # H = 10000 + 0.5 * 1000 * 1^2 = 10500 Pa
        assert abs(H.item() - 10500.0) < 1e-4

    def test_viscous_dissipation(self):
        shear = torch.tensor([[100.0]], dtype=torch.float32)
        mu = torch.tensor([[0.0035]], dtype=torch.float32)
        phi = compute_viscous_dissipation_rate(shear, mu)
        # Phi = 0.0035 * 100^2 = 35.0 W/m^3
        assert abs(phi.item() - 35.0) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
class TestCudaExecution:
    def test_residuals_on_cuda(self):
        device = torch.device("cuda:0")
        coords = torch.randn((128, 4), device=device, requires_grad=True)
        # Connected network layer so fields has grad_fn linked to coords
        net = torch.nn.Sequential(
            torch.nn.Linear(4, 16),
            torch.nn.Tanh(),
            torch.nn.Linear(16, 4),
        ).to(device)
        fields = net(coords)

        res = compute_navier_stokes_residuals(
            coords=coords,
            fields=fields,
            rheology=NewtonianRheology(),
            create_graph=False,
        )
        assert res.continuity.device.type == "cuda"
        assert res.momentum_x.device.type == "cuda"
