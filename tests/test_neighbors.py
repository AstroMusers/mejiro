"""Tests for ``mejiro.neighbors``, which draws the other galaxies in a scene, and for how
``SyntheticImage`` and step 04 use them."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units as u
from astropy.cosmology import Planck18
from astropy.table import Table

from mejiro.galaxy_galaxy import Sample1, SampleBELLS, SampleGG
from mejiro.instruments.roman import Roman
from mejiro.neighbors import (COLUMNS, FieldGalaxies, NeighborModel, Satellites, Scene, build_models,
                              draw_neighbors, quiescent_effective_radius, shear_on_arcs, velocity_dispersion)
from mejiro.pipeline._04_create_synthetic_images import _draw_neighbors, _find_galaxy_tables
from mejiro.synthetic_image import SyntheticImage, _to_plain_float

BANDS = ('F106', 'F129')
AREA = 0.01  # deg^2


def galaxies(number, seed, **columns):
    rng = np.random.default_rng(seed)
    table = Table({
        'z': rng.uniform(0.1, 3, number),
        'ellipticity': rng.uniform(0, 0.8, number),
        'stellar_mass': 10 ** rng.uniform(7, 11, number),
        'angular_size': rng.uniform(0.1, 0.5, number) * u.arcsec,
        'mag_F129': rng.uniform(18, 30, number),
    })
    table['mag_F106'] = table['mag_F129'] + 0.3
    for name, values in columns.items():
        table[name] = values
    return table


@pytest.fixture(scope='module')
def galaxy_table():
    """Like a step 01a table, with 6000 galaxies spread evenly over 18 < F129 < 30."""
    return {'red_galaxies': galaxies(1000, 1), 'blue_galaxies': galaxies(5000, 2)}


@pytest.fixture
def scene(galaxy_table):
    return Scene(fov_arcsec=10., bands=BANDS, z_lens=0.5, cosmo=Planck18,
                 lens_magnitudes={'F106': 19.7, 'F129': 19.}, lens_stellar_mass=2e11, lens_halo_mass=1e13,
                 lens_center=(0.1, -0.2), galaxy_table=galaxy_table, galaxy_table_area=AREA)


@pytest.fixture
def satellites():
    return Satellites(band='F129', mag_limit=26.)


@pytest.fixture
def field():
    return FieldGalaxies(band='F129', mag_limit=28.)


def rng(seed=0):
    return np.random.default_rng(seed)


# satellites

def test_more_massive_halos_have_more_satellites(scene, satellites):
    numbers = [satellites.expected_number(replace(scene, lens_halo_mass=mass)) for mass in (1e12, 1e13, 1e14)]
    assert numbers == sorted(numbers)
    assert 0.1 < numbers[1] < 3  # and even a massive galaxy has only a few in its tile


def test_a_deeper_limit_gives_more_satellites(scene):
    numbers = [Satellites('F129', limit).expected_number(scene) for limit in (21, 24, 27)]
    assert numbers == sorted(numbers) and numbers[0] < numbers[-1]


def test_no_satellites_brighter_than_the_lens_galaxy(scene):
    model = Satellites('F129', mag_limit=18.5)
    assert model.expected_number(scene) == 0
    assert len(model.draw(scene, rng())) == 0


def test_a_wide_scene_has_every_satellite(scene, satellites):
    """It's somewhat more than the number within R200c, since the line of sight goes further."""
    within_r200 = satellites._mass_function(scene)[1][-1]
    wide = satellites.expected_number(replace(scene, fov_arcsec=1000.))
    assert within_r200 < wide < 1.5 * within_r200
    assert wide == pytest.approx(satellites.expected_number(replace(scene, fov_arcsec=2000.)))


def test_satellites_match_their_host(scene, satellites):
    drawn = satellites.sample(scene, 5000, rng())
    assert np.all(drawn['z'] == scene.z_lens)
    assert not np.any(drawn['lensed'])
    assert np.all((drawn['mag_F129'] > 19) & (drawn['mag_F129'] < 26))
    # nearly the host's color, F106 - F129 = 0.7, and slightly bluer when fainter
    color = drawn['mag_F106'] - drawn['mag_F129']
    assert np.median(color) == pytest.approx(0.7, abs=0.1)
    assert np.std(color) < 0.1
    faint = drawn['mag_F129'] > np.median(drawn['mag_F129'])
    assert np.median(color[faint]) < np.median(color[~faint])


def test_satellites_follow_the_halo_profile(scene, satellites):
    drawn = satellites.sample(scene, 50000, rng())
    x, y = drawn['x'] - 0.1, drawn['y'] + 0.2
    assert max(np.abs(x).max(), np.abs(y).max()) <= scene.half_width + 1e-6
    # all azimuths are equally likely well inside the square, and the profile is centrally concentrated
    r = np.hypot(x, y)
    expected = satellites._enclosed(scene, np.array([2., 4.]))
    assert np.mean(r < 2) / np.mean(r < 4) == pytest.approx(expected[0] / expected[1], abs=0.02)
    assert np.mean(x[r < 4] > 0) == pytest.approx(0.5, abs=0.02)
    assert np.mean(r < 2) > np.pi * 2 ** 2 / (2 * scene.half_width) ** 2


def test_satellites_say_what_is_missing(scene, satellites):
    with pytest.raises(ValueError, match='lens_halo_mass'):
        satellites.expected_number(replace(scene, lens_halo_mass=None))
    with pytest.raises(ValueError, match='F158'):
        satellites.expected_number(replace(scene, bands=('F158',)))


def test_dwarf_sizes_level_off():
    """The relation that SkyPy extrapolates makes them point-like."""
    dwarf, giant = quiescent_effective_radius([1e7, 2e11], [0.5, 0.5])
    assert 0.5 < dwarf < 3 < giant


# field galaxies

def test_field_galaxies_have_the_tables_density(scene, field):
    density = 5000 / AREA / 3600 ** 2  # 18 < F129 < 28 is 10/12 of 6000 galaxies
    assert field.expected_number(scene) == pytest.approx(density * 12 ** 2, rel=0.05)  # with 1" of padding
    bright_cut = replace(field, mag_bright=23.)
    assert bright_cut.expected_number(scene) == pytest.approx(field.expected_number(scene) / 2, rel=0.05)


def test_field_galaxies_come_from_the_table(scene, field):
    drawn = replace(field, mag_bright=21.).sample(scene, 5000, rng())
    assert np.all((drawn['mag_F129'] > 21) & (drawn['mag_F129'] < 28))
    np.testing.assert_allclose(drawn['mag_F106'] - drawn['mag_F129'], 0.3, atol=1e-4)
    assert np.abs(drawn['x']).max() <= scene.half_width


def test_only_field_galaxies_behind_the_lens_are_lensed(scene, field):
    drawn = field.sample(scene, 1000, rng())
    np.testing.assert_array_equal(drawn['lensed'], drawn['z'] > scene.z_lens)
    assert not np.any(replace(field, lens_background=False).sample(scene, 1000, rng())['lensed'])


def test_field_galaxies_need_a_table(scene, field):
    with pytest.raises(ValueError, match='galaxy_table'):
        field.expected_number(replace(scene, galaxy_table=None))


# drawing from several models

def test_draws_are_reproducible(scene, satellites, field):
    first, again, other = (draw_neighbors([satellites, field], scene, rng(seed)) for seed in (1, 1, 2))
    assert first.colnames == [*COLUMNS, 'mag_F106', 'mag_F129']
    assert np.all(first == again)
    assert len(first) != len(other) or not np.array_equal(first['x'], other['x'])


def test_changing_one_model_leaves_the_others_alone(scene, satellites, field):
    few = draw_neighbors([satellites, field], scene, rng())
    many = draw_neighbors([replace(satellites, b0=1.5), field], scene, rng())
    few, many = (table[table['model'] == 'FieldGalaxies'] for table in (few, many))
    np.testing.assert_array_equal(few['x'], many['x'])


def test_no_models_give_an_empty_table(scene):
    table = draw_neighbors([], scene, rng())
    assert len(table) == 0
    assert table.colnames == [*COLUMNS, 'mag_F106', 'mag_F129']


def test_build_models():
    assert build_models(None) == []
    assert build_models([
        {'model': 'satellites', 'band': 'F129', 'mag_limit': 28, 'color_scatter': 0.1},
        {'model': 'mejiro.neighbors:FieldGalaxies', 'band': 'F129', 'mag_limit': 28},
    ]) == [Satellites('F129', 28, color_scatter=0.1), FieldGalaxies('F129', 28)]


@pytest.mark.parametrize('spec', [{'model': 'satelites'}, {'band': 'F129', 'mag_limit': 28}])
def test_unknown_model(spec):
    with pytest.raises(ValueError, match='Unknown neighbor model'):
        build_models([spec])


def test_a_model_only_needs_a_number_and_a_sample(scene, satellites):
    @dataclass
    class AlwaysThree(NeighborModel):
        def expected_number(self, scene):
            return 3

        def sample(self, scene, number, rng):
            return satellites.sample(scene, number, rng)

        def draw(self, scene, rng):
            return self.sample(scene, 3, rng)

    drawn = draw_neighbors([AlwaysThree()], scene, rng())
    assert list(drawn['model']) == ['AlwaysThree'] * 3


# keeping the arcs clear

@pytest.fixture
def arcs(scene):
    """The scene, with a ring of arcs from 0.8 to 1.2 arcsec from the lens galaxy at (0.1, -0.2)."""
    return replace(scene, z_source=2., einstein_radius=1., source_offset=0.2)


def shear(scene, r, z=0.5, stellar_mass=1e11, lensed=False):
    """``shear_on_arcs`` of one galaxy at a distance r [arcsec] from the lens galaxy."""
    return shear_on_arcs(Table({'x': [0.1 + r], 'y': [-0.2], 'z': [z], 'lensed': [lensed],
                                'stellar_mass': [stellar_mass]}), scene)[0]


def test_velocity_dispersion():
    np.testing.assert_allclose(velocity_dispersion([10 ** 10.26]), 118.3, rtol=1e-3)
    assert np.all(np.diff(velocity_dispersion([1e8, 1e9, 1e10, 1e11, 1e12])) > 0)


def test_shear_of_an_isothermal_sphere(arcs):
    efficiency = float(Planck18.angular_diameter_distance(0.5, 2.) / Planck18.angular_diameter_distance(2.))
    einstein_radius = 4 * np.pi * (118.3 / 299792.458) ** 2 * 206265 * efficiency
    # 3 arcsec from the outside of the ring, and in the middle of it
    assert shear(arcs, 4.2, stellar_mass=10 ** 10.26) == pytest.approx(einstein_radius / 6, rel=0.01)
    assert shear(arcs, 0., stellar_mass=10 ** 10.26) == pytest.approx(einstein_radius / 1.6, rel=0.01)


def test_shear_depends_on_mass_distance_and_redshift(arcs):
    assert shear(arcs, 2.) > shear(arcs, 4.)
    assert shear(arcs, 2.) > shear(arcs, 2., stellar_mass=1e9)
    assert shear(arcs, 2., z=1.9) < shear(arcs, 2., z=0.5)
    assert shear(arcs, 1., z=2.5) == 0  # behind the source, even on top of the arcs


def test_shear_follows_the_light_rays_behind_the_lens(arcs):
    """The rays from the arcs converge behind the lens galaxy, away from a galaxy outside the ring."""
    assert shear(arcs, 2., z=1.2, lensed=True) < shear(arcs, 2., z=1.2)


def test_massive_neighbors_near_the_arcs_are_left_out(arcs, satellites, field):
    models = [replace(satellites, b0=2.), field]  # with many satellites
    everything = draw_neighbors(models, arcs, rng(), max_shear=None)
    kept = draw_neighbors(models, arcs, rng(), max_shear=0.05)
    assert np.any(everything['shear'] > 0.05)
    assert 0 < len(kept) < len(everything)
    np.testing.assert_array_equal(kept['x'], everything['x'][everything['shear'] <= 0.05])


def test_no_arcs_to_keep_clear(scene, satellites):
    drawn = draw_neighbors([replace(satellites, b0=2.)], scene, rng())
    assert len(drawn) > 0 and np.all(drawn['shear'] == 0)


# the scene around a real lens

def test_scene_from_strong_lens():
    lens = Sample1()
    scene = Scene.from_strong_lens(lens, fov_arcsec=10, bands=BANDS)
    assert scene.lens_stellar_mass == lens.physical_params['lens_stellar_mass']
    assert scene.lens_halo_mass == lens.physical_params['main_halo_mass']
    assert scene.lens_center == (lens.kwargs_lens_light[0]['center_x'], lens.kwargs_lens_light[0]['center_y'])
    assert (scene.z_source, scene.einstein_radius) == (lens.z_source, lens.get_einstein_radius())
    assert scene.source_offset == pytest.approx(0.555, abs=0.001)  # from (0.055, -0.012) to (0.523, -0.309)


def test_scene_halo_mass_is_not_random():
    lens = Sample1()
    del lens.physical_params['main_halo_mass']
    first, second = (Scene.from_strong_lens(lens, 10, BANDS).lens_halo_mass for _ in range(2))
    assert first == second > lens.physical_params['lens_stellar_mass']


# rendering

def one_galaxy(x, y, z=0.2, lensed=False, magnitude=20.):
    return Table({'x': [x], 'y': [y], 'z': [z], 'lensed': [lensed], 'R_sersic': [0.2], 'n_sersic': [1.],
                  'e1': [0.], 'e2': [0.], 'mag_F129': [magnitude]})


def render(lens, **kwargs):
    return SyntheticImage(strong_lens=lens, instrument=Roman(), band='F129', fov_arcsec=10,
                          instrument_params={'detector': 'SCA01', 'detector_position': (2043, 2043)},
                          kwargs_numerics={'supersampling_factor': 5, 'compute_mode': 'regular'}, **kwargs)


def peak(image):
    """Position of the brightest pixel [arcsec]."""
    data = image.neighbors_surface_brightness
    iy, ix = np.unravel_index(data.argmax(), data.shape)
    return np.array(image.coords.map_pix2coord(ix, iy))


def test_neighbor_light_is_added_at_the_right_place():
    without = render(SampleGG(), pieces=True)
    image = render(SampleGG(), pieces=True, neighbors=one_galaxy(3., -2.))
    np.testing.assert_allclose(image.data, without.data + image.neighbors_surface_brightness)
    np.testing.assert_allclose(peak(image), [3., -2.], atol=0.08)
    expected = 10 ** (-0.4 * (20 - _to_plain_float(image.magnitude_zeropoint)))  # [counts/s]
    assert image.neighbors_surface_brightness.sum() == pytest.approx(expected, rel=0.01)


def test_neighbors_behind_the_lens_are_lensed():
    lens = SampleGG()
    neighbor = one_galaxy(3., 0., z=lens.z_source, lensed=True)
    image = render(lens, pieces=True, neighbors=neighbor)
    # the lens equation maps the image back to where the galaxy is
    source = lens.lens_model.ray_shooting(*peak(image), lens.kwargs_lens)
    np.testing.assert_allclose(source, [3., 0.], atol=0.1)
    assert peak(image)[0] > 3.2


def test_deflector_only_lenses_nothing():
    neighbor = one_galaxy(3., 0., z=3., lensed=True)
    image = render(SampleGG(), pieces=True, deflector_only=True, neighbors=neighbor)
    np.testing.assert_allclose(peak(image), [3., 0.], atol=0.08)


def test_no_neighbors():
    np.testing.assert_array_equal(render(SampleGG()).data,
                                  render(SampleGG(), neighbors=one_galaxy(0., 0.)[:0]).data)
    image = render(SampleGG())
    assert image.neighbors is None and image.neighbors_surface_brightness is None


def test_neighbors_need_a_zeropoint():
    with pytest.raises(ValueError, match='zeropoint'):
        render(SampleBELLS(), neighbors=one_galaxy(3., 0.))


# step 04

@pytest.fixture
def pipeline(tmp_path):
    return SimpleNamespace(config={'seed': 42, 'survey': {'area': AREA}},
                           step_dir=lambda step: str(tmp_path / step))


def test_step_04_draws_the_same_neighbors_every_time(pipeline, galaxy_table, satellites, field):
    config = {'fov_arcsec': 10, 'bands': list(BANDS), 'neighbors_max_shear': 0.05}

    def draw(seed, deflector_only=False):
        pipeline.config['seed'] = seed
        return _draw_neighbors(Sample1(), pipeline, config, [satellites, field], galaxy_table, deflector_only)

    assert np.all(draw(42) == draw(42))
    assert len(draw(42)) != len(draw(43)) or not np.array_equal(draw(42)['x'], draw(43)['x'])
    assert np.all(draw(42)['shear'] <= 0.05)
    assert np.any(draw(42)['lensed'])
    # a deflector-only system has the same neighbors, which nothing lenses
    assert not np.any(draw(42, deflector_only=True)['lensed'])
    np.testing.assert_array_equal(draw(42, deflector_only=True)['x'], draw(42)['x'])


def test_step_04_only_looks_for_galaxy_tables_if_it_needs_them(pipeline, satellites, field):
    assert _find_galaxy_tables(pipeline, [satellites]) == []
    with pytest.raises(FileNotFoundError, match='step 01a'):
        _find_galaxy_tables(pipeline, [satellites, field])
