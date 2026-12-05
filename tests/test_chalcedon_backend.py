import builtins
from types import SimpleNamespace
import numpy as np
import pytest
from astropy.cosmology import Planck18
import astropy.units as u


def test_strong_lens_simulation_does_not_import_lenstronomy(monkeypatch):
    original_import = builtins.__import__

    def block_import(name, *args, **kwargs):
        if name == 'lenstronomy' or name.startswith('lenstronomy.'):
            raise AssertionError('Native simulation must not import Lenstronomy')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', block_import)
    from mejiro.galaxy_galaxy import GalaxyGalaxy
    from mejiro.synthetic_image import SyntheticImage

    class Detector:
        name = 'Native test detector'
        bands = ['test']

        def default_params(self):
            return {}

        def get_pixel_scale(self, band):
            return 0.05 * u.arcsec / u.pixel

        def get_zeropoint_magnitude(self, band):
            return 25.0

    lens = GalaxyGalaxy(
        'native-sis', None,
        {'lens_model_list': ['SIS'], 'lens_light_model_list': ['SERSIC_ELLIPSE'],
         'source_light_model_list': ['SERSIC_ELLIPSE'], 'lens_redshift_list': [0.5],
         'source_redshift_list': [1.5], 'z_source': 1.5, 'cosmo': Planck18},
        {'kwargs_lens': [{'theta_E': 1.0}],
         'kwargs_lens_light': [{'amp': 0.1, 'R_sersic': 0.3, 'n_sersic': 1.0, 'e1': 0.0, 'e2': 0.0}],
         'kwargs_source': [{'amp': 1.0, 'R_sersic': 0.05, 'n_sersic': 1.0,
                            'center_x': 0.1, 'center_y': 0.0, 'e1': 0.0, 'e2': 0.0}],
         'kwargs_ps': []},
    )
    image = SyntheticImage(lens, Detector(), 'test', fov_arcsec=4.0, pieces=True)

    assert image.data.shape == (81, 81)
    assert np.isfinite(image.data).all()
    assert image.source_surface_brightness.max() > 0
    np.testing.assert_allclose(image.data, image.source_surface_brightness + image.lens_surface_brightness)
    positions = lens.get_image_positions()
    np.testing.assert_allclose(np.sort(positions[0]), [-0.9, 1.1], atol=1e-6)
    assert lens.get_lens_cosmo().sis_theta_E2sigma_v(1.0) > 0


def test_native_image_uses_each_extended_source_redshift(monkeypatch):
    from chalcedon import ImageModel, LightModel, LensModel
    from mejiro.galaxy_galaxy import GalaxyGalaxy
    from mejiro.synthetic_image import SyntheticImage

    original_import = builtins.__import__

    def block_import(name, *args, **kwargs):
        if name == 'lenstronomy' or name.startswith('lenstronomy.'):
            raise AssertionError('Native source-plane rendering must not import Lenstronomy')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', block_import)

    class Detector:
        name = 'Native multi-source test detector'
        bands = ['test']

        def default_params(self):
            return {}

        def get_pixel_scale(self, band):
            return 0.05 * u.arcsec / u.pixel

        def get_zeropoint_magnitude(self, band):
            return 25.0

    mass = [{'theta_E': 0.2}]
    sources = [{'amp': 1.0, 'sigma': 0.1, 'center_x': 0.05, 'center_y': 0.0},
               {'amp': 0.5, 'sigma': 0.16, 'center_x': 0.0, 'center_y': -0.08}]
    redshifts = [0.2, 1.2]
    lens = GalaxyGalaxy(
        'multi-source', None,
        {'lens_model_list': ['SIS'], 'lens_light_model_list': [],
         'source_light_model_list': ['GAUSSIAN', 'GAUSSIAN'], 'lens_redshift_list': [0.3],
         'source_redshift_list': redshifts, 'z_source': 2.0, 'cosmo': Planck18},
        {'kwargs_lens': mass, 'kwargs_source': sources, 'kwargs_lens_light': [], 'kwargs_ps': []},
        physical_params={'einstein_radius': 0.2},
    )
    image = SyntheticImage(lens, Detector(), 'test', fov_arcsec=1.0, pieces=True)
    native = ImageModel(
        image.pixel_grid, image.psf_class,
        LensModel(['SIS'], multi_plane=True, lens_redshift_list=[0.3], z_source=2.0, cosmo=Planck18),
        LightModel(['GAUSSIAN', 'GAUSSIAN']), LightModel([]),
        kwargs_numerics=image.kwargs_numerics, source_redshift_list=redshifts,
    )
    expected = native.image(mass, sources, [])
    np.testing.assert_allclose(image.data, expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(image.source_surface_brightness, expected, rtol=1e-13, atol=1e-15)
    wrong_reference = ImageModel(image.pixel_grid, image.psf_class, lens.lens_model,
                                LightModel(['GAUSSIAN', 'GAUSSIAN']), LightModel([]),
                                kwargs_numerics=image.kwargs_numerics).image(mass, sources, [])
    assert not np.allclose(image.data, wrong_reference)
    positions = lens.get_image_positions()
    np.testing.assert_allclose(positions[0], [0.05], atol=1e-7)
    np.testing.assert_allclose(positions[1], [0.0], atol=1e-7)
    with pytest.raises(NotImplementedError, match='Distinct source planes'):
        SyntheticImage(lens, Detector(), 'test', backend='lenstronomy')


def test_distinct_source_planes_reject_older_chalcedon_before_rendering(monkeypatch):
    import mejiro.synthetic_image as synthetic_image

    class OlderImageModel:
        def __init__(self, data_class, psf_class, lens_model_class, source_model_class,
                     lens_light_model_class, point_source_class=None, kwargs_numerics=None):
            raise AssertionError('The older image model must not be constructed')

    backend = SimpleNamespace(ImageModel=OlderImageModel)
    monkeypatch.setattr(synthetic_image, 'get_backend', lambda name: backend)
    lens = SimpleNamespace(backend='chalcedon', has_distinct_source_planes=True)

    with pytest.raises(ImportError, match='source_redshift_list'):
        synthetic_image.SyntheticImage(lens, object(), 'test')


def test_builtin_analytic_sample_uses_native_model(monkeypatch):
    original_import = builtins.__import__

    def block_import(name, *args, **kwargs):
        if name == 'lenstronomy' or name.startswith('lenstronomy.'):
            raise AssertionError('Native sample must not import Lenstronomy')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', block_import)
    from mejiro.galaxy_galaxy import SampleGG

    lens = SampleGG()
    source_x, source_y = lens.lens_model.ray_shooting([1.0], [0.2], lens.kwargs_lens)
    assert np.isfinite(source_x).all() and np.isfinite(source_y).all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_synthetic_image_maggies_reuses_shared_magnitude_conversion(dtype, monkeypatch):
    from unittest.mock import Mock
    import tdpy.astro as astro
    from tdpy.exoplanet import relative_flux_from_delta_magnitude
    from mejiro.synthetic_image import SyntheticImage

    image = SyntheticImage.__new__(SyntheticImage)
    image.data = np.array([[1.25, 2.75], [0.5, 8.3]], dtype=dtype)
    image.magnitude_zeropoint = 25.3  # [mag]
    magnitude = -2.5 * np.log10(np.sum(image.data)) + image.magnitude_zeropoint  # [mag]
    expected = float(relative_flux_from_delta_magnitude(magnitude))
    shared = Mock(wraps=astro.magnitude_from_flux_at_zeropoint)
    monkeypatch.setattr(astro, 'magnitude_from_flux_at_zeropoint', shared)
    assert image.get_maggies() == expected
    shared.assert_called_once_with(np.sum(image.data), image.magnitude_zeropoint)


def test_synthetic_image_maggies_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.astro
import tdpy.util
from tdpy.exoplanet import relative_flux_from_delta_magnitude
assert callable(tdpy.astro.magnitude_from_flux_at_zeropoint)
from mejiro.synthetic_image import SyntheticImage
image = SyntheticImage.__new__(SyntheticImage)
image.data = np.array([[1.25, 2.75], [0.5, 8.3]], dtype=np.float32)
image.magnitude_zeropoint = 25.3
expected = float(relative_flux_from_delta_magnitude(-2.5 * np.log10(image.data.sum()) + 25.3))
assert image.get_maggies() == expected
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_roman_sample_renders_without_lenstronomy_and_preserves_reference_images(monkeypatch):
    original_import = builtins.__import__

    def block_import(name, *args, **kwargs):
        if name == 'lenstronomy' or name.startswith('lenstronomy.'):
            raise AssertionError('Roman simulation must not import Lenstronomy')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', block_import)
    from mejiro.galaxy_galaxy import SampleGG
    from mejiro.instruments.roman import Roman
    from mejiro.synthetic_image import SyntheticImage

    lens = SampleGG()
    image = SyntheticImage(lens, Roman(), 'F129', fov_arcsec=4.0, pieces=True)
    positions = lens.get_image_positions()

    assert np.isfinite(image.data).all()
    assert image.data.sum() > 0
    zeropoint = getattr(image.magnitude_zeropoint, 'value', image.magnitude_zeropoint)  # [mag]
    expected_maggies = float(image.data.sum()) * 10.0**(-0.4 * zeropoint)
    assert image.get_maggies() == pytest.approx(expected_maggies, rel=1e-13)
    np.testing.assert_allclose(image.data, image.lens_surface_brightness + image.source_surface_brightness)
    np.testing.assert_allclose(positions[0], [1.12731457, -0.56841653], atol=1e-6)
    np.testing.assert_allclose(positions[1], [-1.50967129, 0.57814324], atol=1e-6)


def test_jwst_and_lsst_instrument_defaults_do_not_import_lenstronomy(monkeypatch):
    original_import = builtins.__import__

    def block_import(name, *args, **kwargs):
        if name == 'lenstronomy' or name.startswith('lenstronomy.'):
            raise AssertionError('Instrument configuration must not import Lenstronomy')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', block_import)
    from mejiro.instruments.jwst import JWST
    from mejiro.instruments.lsst import LSST

    jwst = JWST()
    lsst = LSST()

    assert jwst.get_zeropoint_magnitude('F115W') == 28.02
    assert lsst.get_zeropoint_magnitude('r') == 28.13
    assert jwst.get_pixel_scale('F115W').value == 0.031
    assert lsst.get_psf_fwhm('r').value == 0.73


def test_native_lens_light_subtraction_requires_no_external_lensing_engine(monkeypatch):
    from chalcedon import LightModel
    from chalcedon.imaging import make_grid_with_coordtransform
    from mejiro.analysis.lens_subtraction import fit_sersic

    parameters = {'amp': 2.0, 'R_sersic': 0.3, 'n_sersic': 1.0,
                  'center_x': 0.0, 'center_y': 0.0, 'e1': 0.1, 'e2': 0.0}
    coordinates = make_grid_with_coordtransform(31, 0.05)
    image = LightModel(['SERSIC_ELLIPSE']).surface_brightness(coordinates[0], coordinates[1], [parameters]).reshape(31, 31)

    recovered, fitted, result = fit_sersic(image, 0.05, initial_kwargs=parameters)

    np.testing.assert_allclose(fitted, image, atol=1e-7)
    assert recovered['R_sersic'] == pytest.approx(0.3, rel=1e-4)


def test_native_example_renders_without_lenstronomy(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path
    import matplotlib.image as mpimg

    original_import = builtins.__import__

    def block_import(name, *args, **kwargs):
        if name == 'lenstronomy' or name.startswith('lenstronomy.'):
            raise AssertionError('Native example must not import Lenstronomy')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', block_import)
    path = Path(__file__).parents[1] / 'examples' / 'native_strong_lens.py'
    specification = importlib.util.spec_from_file_location('native_strong_lens_example', path)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    output_path = tmp_path / 'native_strong_lens.png'
    image = example.run_example(output_path)

    assert np.isfinite(image.data).all()
    assert image.source_surface_brightness.sum() > 0
    assert mpimg.imread(output_path)[..., :3].min() < 0.8


@pytest.mark.parametrize('sample_name', ['Sample1', 'Sample2', 'SampleSL2S', 'SampleBELLS'])
def test_builtin_halo_and_shapelet_samples_render_with_native_backend(monkeypatch, sample_name):
    original_import = builtins.__import__

    def block_import(name, *args, **kwargs):
        if name == 'lenstronomy' or name.startswith('lenstronomy.'):
            raise AssertionError('Built-in scene must not import Lenstronomy')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', block_import)
    from mejiro import galaxy_galaxy
    from mejiro.instruments.roman import Roman
    from mejiro.synthetic_image import SyntheticImage

    lens = getattr(galaxy_galaxy, sample_name)()
    image = SyntheticImage(lens, Roman(), 'F129', fov_arcsec=3.0, pieces=True)

    assert np.isfinite(image.data).all()
    assert image.source_surface_brightness.max() > 0
    np.testing.assert_allclose(image.data, image.lens_surface_brightness + image.source_surface_brightness)