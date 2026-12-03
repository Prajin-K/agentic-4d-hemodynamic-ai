"""Unit test suite for 3D vascular geometry and morphology extraction."""

import math
import pytest
import numpy as np
import pyvista as pv
import torch

from src.geometry import (
    NormalizationParams,
    BoundarySurfaces,
    VascularMeshProcessor,
    VascularMorphologyFeatures,
    compute_curve_curvature,
    compute_tortuosity_index,
    compute_bifurcation_angle,
    VascularMorphologyExtractor,
)


@pytest.fixture
def synthetic_cylinder_mesh():
    """Generates an idealized straight cylinder mesh (radius=10mm, length=100mm along Z)."""
    R = 0.010
    L = 0.100
    cylinder = pv.Cylinder(
        center=(0, 0, L / 2.0),
        direction=(0, 0, 1),
        radius=R,
        height=L,
        resolution=40,
        capping=True,
    )
    return cylinder


@pytest.fixture
def synthetic_bent_mesh():
    """Generates a curved tube to test tortuosity and curvature."""
    # Semi-torus / U-bend
    t = np.linspace(0, np.pi, 50)
    R_bend = 0.030
    x = R_bend * np.cos(t)
    y = np.zeros_like(t)
    z = R_bend * np.sin(t)
    points = np.vstack([x, y, z]).T
    spline = pv.Spline(points, 100)
    tube = spline.tube(radius=0.005, capping=True)
    return tube


class TestNormalizationParams:
    def test_round_trip_numpy(self):
        center = np.array([0.05, -0.02, 0.10])
        scale = 0.08
        bounds = np.array([center[0] - scale, center[0] + scale,
                           center[1] - scale, center[1] + scale,
                           center[2] - scale, center[2] + scale])
        norm = NormalizationParams(center=center, scale=scale, spatial_bounds=bounds)

        pts = np.array([
            [0.05, -0.02, 0.10],
            [0.10, 0.02, 0.05],
            [0.00, -0.05, 0.15],
        ])

        pts_norm = norm.transform(pts)
        pts_rec = norm.inverse_transform(pts_norm)

        # Center should map to [0, 0, 0]
        np.testing.assert_allclose(pts_norm[0], [0.0, 0.0, 0.0], atol=1e-6)
        # All normalized points should lie within [-1, 1]
        assert np.all(np.abs(pts_norm) <= 1.0 + 1e-6)
        # Round trip should perfectly restore originals
        np.testing.assert_allclose(pts, pts_rec, atol=1e-6)

    def test_round_trip_torch(self):
        center = np.array([0.0, 0.0, 0.05])
        scale = 0.05
        norm = NormalizationParams(center=center, scale=scale, spatial_bounds=np.zeros(6))

        pts_t = torch.tensor([[0.0, 0.0, 0.05], [0.02, -0.01, 0.08]], dtype=torch.float32)
        pts_norm_t = norm.transform(pts_t)
        pts_rec_t = norm.inverse_transform(pts_norm_t)

        torch.testing.assert_close(pts_t, pts_rec_t, atol=1e-6, rtol=1e-5)


class TestVascularMeshProcessor:
    def test_mesh_loading_and_normalization(self, synthetic_cylinder_mesh):
        proc = VascularMeshProcessor(synthetic_cylinder_mesh)
        assert proc.surface_mesh.n_points > 0
        assert proc.normalization_params.scale > 0

    def test_interior_point_sampling(self, synthetic_cylinder_mesh):
        proc = VascularMeshProcessor(synthetic_cylinder_mesh)
        num_pts = 500
        # Sample normalized points
        norm_pts = proc.sample_interior_points(num_points=num_pts, normalize=True)
        assert norm_pts.shape == (num_pts, 3)
        assert np.all(np.abs(norm_pts) <= 1.0 + 1e-4)

        # Sample physical points
        phys_pts = proc.sample_interior_points(num_points=num_pts, normalize=False)
        assert phys_pts.shape == (num_pts, 3)
        # Verify points are within cylinder radius (R = 10mm = 0.01m)
        r = np.sqrt(phys_pts[:, 0] ** 2 + phys_pts[:, 1] ** 2)
        assert np.all(r <= 0.010 + 1e-4)

    def test_boundary_point_sampling(self, synthetic_cylinder_mesh):
        proc = VascularMeshProcessor(synthetic_cylinder_mesh)
        pts, normals = proc.sample_boundary_points(synthetic_cylinder_mesh, num_points=200)

        assert pts.shape == (200, 3)
        assert normals.shape == (200, 3)

        # Normals must have unit magnitude ||n|| = 1.0
        norms = np.linalg.norm(normals, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-3)


class TestMorphologyMetrics:
    def test_straight_cylinder_tortuosity(self):
        # A straight line along Z
        z = np.linspace(0.0, 0.100, 50)
        pts = np.zeros((50, 3))
        pts[:, 2] = z

        total_len, euc_dist, tortuosity = compute_tortuosity_index(pts)
        assert abs(total_len - 0.100) < 1e-6
        assert abs(euc_dist - 0.100) < 1e-6
        assert abs(tortuosity) < 1e-6

    def test_curved_line_tortuosity_and_curvature(self):
        # S-bend curve
        t = np.linspace(0, 2 * np.pi, 100)
        x = 0.02 * np.sin(t)
        y = np.zeros_like(t)
        z = np.linspace(0, 0.100, 100)
        pts = np.vstack([x, y, z]).T

        total_len, euc_dist, tortuosity = compute_tortuosity_index(pts)
        assert total_len > euc_dist
        assert tortuosity > 0.05

        kappa = compute_curve_curvature(pts)
        assert np.all(kappa >= 0.0)
        assert np.mean(kappa) > 0.0

    def test_bifurcation_angle(self):
        trunk = np.array([[0, 0, 0], [0, 0, 10]], dtype=float)
        # Left branch at 45 deg, right branch at -45 deg -> 90 deg total
        left = np.array([[0, 0, 10], [5, 0, 15]], dtype=float)
        right = np.array([[0, 0, 10], [-5, 0, 15]], dtype=float)

        angle = compute_bifurcation_angle(trunk, left, right)
        assert abs(angle - 90.0) < 1.0

    def test_morphology_extractor_cylinder(self, synthetic_cylinder_mesh):
        extractor = VascularMorphologyExtractor(synthetic_cylinder_mesh)
        inlet_c = np.array([0.0, 0.0, 0.005])
        outlet_c = np.array([0.0, 0.0, 0.095])

        features = extractor.extract_full_features(
            inlet_center=inlet_c,
            outlet_center=outlet_c,
            num_slices=20,
        )

        assert features.tortuosity_index < 0.05
        # Radius = 10mm -> Diameter should be ~20mm
        assert abs(features.mean_diameter_mm - 20.0) < 2.0
        assert features.stenosis_percentage < 15.0

        feat_vector = features.to_feature_vector()
        assert feat_vector.shape == (8,)
        assert not torch.isnan(feat_vector).any()

    def test_bifurcation_centerline_stays_inside_branch(self):
        """Regression test: branch-aware slicing must isolate a single daughter branch."""
        trunk_r, branch_r = 0.010, 0.007
        trunk_l, branch_l = 0.060, 0.040
        theta = math.radians(35.0)

        trunk = pv.Cylinder(
            center=(0.0, 0.0, trunk_l / 2.0),
            direction=(0.0, 0.0, 1.0),
            radius=trunk_r,
            height=trunk_l,
            resolution=50,
            capping=True,
        )
        left = pv.Cylinder(
            center=((branch_l / 2.0) * math.sin(theta), 0.0, trunk_l + (branch_l / 2.0) * math.cos(theta)),
            direction=(math.sin(theta), 0.0, math.cos(theta)),
            radius=branch_r,
            height=branch_l,
            resolution=40,
            capping=True,
        )
        right = pv.Cylinder(
            center=(-(branch_l / 2.0) * math.sin(theta), 0.0, trunk_l + (branch_l / 2.0) * math.cos(theta)),
            direction=(-math.sin(theta), 0.0, math.cos(theta)),
            radius=branch_r,
            height=branch_l,
            resolution=40,
            capping=True,
        )
        bif_mesh = trunk.merge([left, right])

        inlet_c = np.array([0.0, 0.0, 0.0])
        apex_c = np.array([0.0, 0.0, trunk_l])
        left_out = np.array([branch_l * math.sin(theta), 0.0, trunk_l + branch_l * math.cos(theta)])

        extractor = VascularMorphologyExtractor(bif_mesh)
        cl, _, diams = extractor.trace_branch_aware_centerline(
            waypoints=[inlet_c, apex_c, left_out],
            num_slices_per_seg=15,
        )

        # Left path must never drift into the opposite (-X) branch
        assert np.min(cl[:, 0]) >= -1e-4
        # Trunk diameter ~ 20mm, branch diameter ~ 14mm (no 25mm combined-branch spike)
        assert abs(np.mean(diams[1:16]) * 1e3 - 20.0) < 0.5
        assert abs(np.mean(diams[17:-1]) * 1e3 - 14.0) < 0.5
        # Curvature must have no multi-branch jump spike
        kappa = compute_curve_curvature(cl)
        assert np.max(kappa) < 300.0
