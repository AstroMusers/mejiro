from pathlib import Path

import astropy.units as u
from astropy.constants import G, c
from astropy.cosmology import Planck18
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
import pandas as pd
import pytest

from projects.hwo.pipeline import plot_dinos_einstein_parameters as plotting


def test_einstein_mass_paths_share_original_distance_arithmetic(monkeypatch):
    from unittest.mock import Mock

    shared = Mock(wraps=plotting._einstein_mass_from_distances)
    monkeypatch.setattr(plotting, '_einstein_mass_from_distances', shared)
    sample = plotting.load_lens_parameters(plotting.DEFAULT_CATALOG)
    theta_radians = (sample.theta_E.to_numpy() * u.arcsec).to_value(u.rad)  # [rad]
    expected_catalog = (c**2 / (4 * G) * theta_radians**2 * sample.D_l_angular_diameter_Gpc.to_numpy()
                        * sample.D_s_angular_diameter_Gpc.to_numpy()
                        / sample.D_ls_angular_diameter_Gpc.to_numpy() * u.Gpc).to_value(u.Msun)
    np.testing.assert_array_equal(sample.M_Einstein_Msun.to_numpy(), expected_catalog)
    assert shared.call_args.kwargs == {'distance_unit': u.Gpc}

    lens_redshift = np.array([0.1, 0.6, 1.8])
    source_redshift = np.array([1.5, 2.5, 9.0])
    angle = np.array([0.1, 1.0, 3.0])  # [arcsec]
    lens_distance = Planck18.angular_diameter_distance(lens_redshift)
    source_distance = Planck18.angular_diameter_distance(source_redshift)
    between = Planck18.angular_diameter_distance(lens_redshift, source_redshift)
    theta_radians = (angle * u.arcsec).to_value(u.rad)  # [rad]
    expected = (c**2 / (4 * G) * theta_radians**2 * lens_distance * source_distance / between).to_value(u.Msun)
    np.testing.assert_array_equal(plotting.einstein_mass_msun(angle, lens_redshift, source_redshift), expected)
    assert shared.call_count == 2


def test_einstein_mass_and_radius_are_inverse_over_full_lens_range():
    masses = np.geomspace(0.1, 1e16, 100)  # [Msun]
    redshifts = np.geomspace(1e-12, 4., 100)
    angles = plotting.einstein_radius_arcsec(masses, redshifts, 9.)
    recovered = plotting.einstein_mass_msun(angles, redshifts, 9.)
    np.testing.assert_allclose(recovered, masses, rtol=1e-12)
    np.testing.assert_allclose(plotting.einstein_radius_arcsec(4. * masses, redshifts, 9.),
                               2. * angles, rtol=1e-12)


def test_solar_einstein_angle_matches_nearby_limit():
    forward, inverse = plotting.distance_axis_functions()
    solar_distance = 1. * u.AU  # [AU]
    redshifts = np.geomspace(1e-18, 9., 40001)
    distance_grid = Planck18.comoving_distance(redshifts).to_value(u.AU)  # [AU]
    solar_redshift = np.interp(1., distance_grid, redshifts)
    angle = plotting.einstein_radius_arcsec(1., solar_redshift, 9.)
    expected = np.sqrt((4. * G * u.Msun / (c**2 * solar_distance)).to_value(u.dimensionless_unscaled))
    np.testing.assert_allclose(angle, expected * u.rad.to(u.arcsec), rtol=1e-8)
    distances = np.geomspace(.1, Planck18.comoving_distance(9.).to_value(u.AU), 1000)
    np.testing.assert_allclose(inverse(forward(distances)), distances, rtol=1e-10)
    assert np.all(np.diff(forward(distances)) > 0)


def test_invalid_lens_source_order_is_masked():
    angles = plotting.einstein_radius_arcsec(1., [0.1, 1., 2.], 1.)
    assert np.isfinite(angles[0]) and np.isnan(angles[1:]).all()


@pytest.mark.parametrize('extension', ['png', 'pdf'])
def test_independent_figures_and_exact_lens_mass_contours(tmp_path, monkeypatch, extension):
    from unittest.mock import Mock
    from tdpy.numerics import find_nearest_index

    assert plotting.find_nearest_index is find_nearest_index
    nearest = Mock(wraps=find_nearest_index)
    monkeypatch.setattr(plotting, 'find_nearest_index', nearest)
    sample = plotting.load_lens_parameters(plotting.DEFAULT_CATALOG)
    original_sample = sample.copy(deep=True)
    captured = []

    def inspect_figure(figure, output, **kwargs):
        axis = figure.axes[0]
        assert len(figure.axes) == 3
        redshift_axis = figure.axes[1]
        np.testing.assert_allclose(axis.get_xlim(), redshift_axis.get_xlim())
        assert all(float(label.get_text()) >= .01 for label in redshift_axis.get_xticklabels())
        if str(output).endswith('_source_mass.' + extension):
            assert axis.get_xlim()[0] < sample.D_s_comoving_AU.min()
            assert axis.get_ylim()[1] > sample.M_Einstein_Msun.max()
        if str(output).endswith('_distance_distance.' + extension):
            assert axis.get_ylim()[1] > sample.D_s_comoving_AU.max()
        if str(output).endswith('_lens_mass.' + extension):
            annotations = {text.get_text(): text for text in axis.texts}
            for name, mass, distance_pc in [
                ('LAWD 37', .56, 4.6), ('Proxima Cen', .150, 1.3),
                ('OGLE-2011-BLG-0462', 7.15, 1520.),
            ]:
                np.testing.assert_allclose(annotations[name].xy,
                                           (distance_pc * plotting.PC_TO_AU, mass))
            np.testing.assert_allclose(annotations['Stein 2051 B'].xy,
                                       ((17 * u.lyr).to_value(u.AU), .675))
            np.testing.assert_allclose(
                annotations['Pulsar-timing DM candidate'].xy,
                (np.sqrt(.77**2 + .38**2 + .21**2) * 1e3 * plotting.PC_TO_AU, 2.45e7),
            )
            candidate = next(line for line in axis.lines
                             if line.get_gid() == 'pulsar-timing-dm-candidate')
            assert candidate.get_marker() == 's'
            assert candidate.get_markerfacecolor() == 'none'
            for name, redshift, mass, theta_e in [
                ('IRC 0218 lens', 1.62, 1.8e11, .38),
                ('J1721+8842 far lens', 1.885, 2.31e11, .359),
            ]:
                np.testing.assert_allclose(annotations[name].xy,
                                           (Planck18.comoving_distance(redshift).to_value(u.AU), mass))
                marker = next(artist for artist in axis.collections
                              if artist.get_gid() == f'distant-lens-{redshift:g}')
                np.testing.assert_allclose(marker.get_array(), [theta_e])
            field = axis.collections[0].get_array()
            assert field.shape == (160, 720)
            assert not np.ma.getmaskarray(field).any()
            assert np.isfinite(field).all() and (field > 0).all()
            assert axis.get_ylim()[0] == pytest.approx(.1)
            contours = [line for line in axis.lines if str(line.get_gid()).startswith('einstein-contour-')]
            assert len(contours) == 6
            labels = [text for text in axis.texts
                      if str(text.get_gid()).startswith('einstein-contour-label-')]
            assert len(labels) == len(contours)
            assert all(label.get_bbox_patch() is None for label in labels)
            assert all(label.get_text().endswith('"') for label in labels)
            assert all(np.isnan(line.get_ydata()).any() for line in contours)
            assert '1 AU' in [label.get_text() for label in axis.get_xticklabels()]
            assert {'1 Gpc', '3 Gpc', '5 Gpc', '7 Gpc'} <= {
                label.get_text() for label in axis.get_xticklabels()
            }
            renderer = figure.canvas.get_renderer()
            for name in ('IRC 0218 lens', 'J1721+8842 far lens'):
                for contour_label in labels:
                    assert not Text.get_window_extent(annotations[name], renderer).overlaps(
                        contour_label.get_window_extent(renderer))
            nearby_labels = [annotations[name] for name in
                             ('Sirius B', 'LAWD 37', 'Stein 2051 B', 'Proxima Cen')]
            for index, label in enumerate(nearby_labels):
                for other in nearby_labels[index + 1:]:
                    assert not Text.get_window_extent(label, renderer).overlaps(
                        Text.get_window_extent(other, renderer))
            bounds = axis.get_window_extent(renderer)
            for label in labels:
                label_bounds = label.get_window_extent(renderer)
                assert bounds.contains(label_bounds.x0, label_bounds.y0)
                assert bounds.contains(label_bounds.x1, label_bounds.y1)
            redshifts = np.concatenate(([0.], np.geomspace(1e-18, 9., 40001)))
            distances = Planck18.comoving_distance(redshifts).to_value(u.AU)  # [AU]
            for line, level in zip(contours, [.01, .1, 1., 10., 100., 1000.]):
                lens_distance, mass = line.get_data()
                valid = np.isfinite(mass)
                lens_redshift = np.interp(lens_distance[valid], distances, redshifts)
                angle = plotting.einstein_radius_arcsec(mass[valid], lens_redshift, 9.)
                np.testing.assert_allclose(angle, level, rtol=2e-6)
        captured.append(Path(output))

    monkeypatch.setattr(Figure, 'savefig', inspect_figure)
    try:
        outputs = plotting.plot_parameter_space(sample, tmp_path / 'parameters', extension)
    finally:
        plt.close('all')
    assert len(outputs) == len(captured) == 3
    assert len(set(outputs)) == 3
    assert all(output.suffix == '.' + extension for output in outputs)
    pd.testing.assert_frame_equal(sample, original_sample)
    assert nearest.call_count == 6
    for call in nearest.call_args_list:
        values, target = call.args
        assert find_nearest_index(values, target) == np.argmin(np.abs(values - target))