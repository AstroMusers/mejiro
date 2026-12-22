"""Decide which small galaxies share a scene with a strong lens: how many, where, how bright, and
what color.

A :class:`Scene` holds what's known about the lens and its field of view. A
:class:`NeighborModel` takes a scene and draws galaxies for it, and there are two to start with:

- :class:`Satellites`: satellites of the lens galaxy. Their number follows from its halo mass, and
  their colors from its own.
- :class:`FieldGalaxies`: unrelated galaxies along the line of sight, taken from the same SkyPy
  population that the lenses and sources come from.

:func:`draw_neighbors` runs any number of models on a scene and returns one table, which
``mejiro.synthetic_image.SyntheticImage(neighbors=...)`` renders. In the pipeline,
``synthetic_image.neighbors`` in the config lists the models.

To change how neighbors are chosen, subclass :class:`NeighborModel`, or one of the models here to
change only its number (``expected_number``) or only its galaxies' properties (``sample``). The
config can name a class outside of mejiro as ``package.module:ClassName``.

Neighbors have light but no mass. The lens galaxy's mass does deflect the ones behind it. Since a
real galaxy close to an arc would distort it, :func:`draw_neighbors` leaves out any that would
(see :func:`shear_on_arcs`).
"""
import importlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional

import numpy as np
from astropy import units as u
from astropy.constants import c
from astropy.table import Table, vstack

from mejiro.cosmo.cosmo import stellar_to_main_halo_mass
from mejiro.utils import util

# Columns of a neighbor table, before one mag_<band> column [AB mag] for each of the scene's bands
COLUMNS = {
    'model': 'name of the class that drew it',
    'x': 'position [arcsec] from the center of the scene; in the source plane if lensed',
    'y': 'see x',
    'z': 'redshift',
    'lensed': 'whether the lens galaxy deflects its light',
    'R_sersic': 'circularized half-light radius [arcsec]',
    'n_sersic': 'Sersic index',
    'e1': 'eccentricity component, in the lenstronomy convention',
    'e2': 'see e1',
    'stellar_mass': 'stellar mass [M_sun]',
    'shear': 'shear it would add at the nearest arc, if it had mass (see shear_on_arcs)',
}

# Quiescent size-mass relation, Nedkova et al. 2021 (https://arxiv.org/abs/2106.07663), Eq. 3 and
# Table 2: R_e [kpc, major axis] = gamma M^alpha (1 + M / 10^delta)^(beta - alpha). One row per
# redshift bin: bin center, alpha, beta, log10(gamma), delta, log10 of the lowest mass fitted.
QUIESCENT_SIZES = (
    (0.35, 0.04, 1.82, -0.24, 10.94, 7.00),
    (0.75, -0.03, 1.60, 0.48, 10.95, 7.44),
    (1.25, -0.33, 1.25, 3.24, 10.63, 9.20),
    (1.75, -0.17, 1.84, 1.76, 11.09, 9.80),
)
QUIESCENT_SIZES_LOG_MASS_MAX = 11.5  # highest mass fitted
SIZE_SCATTER = 0.2  # [dex]

# Default limit on a neighbor's shear_on_arcs, about what real lenses typically feel from their
# surroundings. Ray-tracing arcs with and without such a neighbor changes their images by 10 to 35%
# (the summed absolute difference, relative to the arcs' flux).
MAX_SHEAR = 0.05
ARC_WIDTH = 0.1  # [arcsec] a neighbor on top of an arc counts as being this far from it


@dataclass(frozen=True)
class Scene:
    """What a :class:`NeighborModel` can base its galaxies on.

    Parameters
    ----------
    fov_arcsec : float
        Side of the (square) image.
    bands : tuple of str
        Bands that every neighbor needs a magnitude in.
    z_lens : float
        Redshift of the lens galaxy.
    cosmo : astropy.cosmology.Cosmology
        The cosmology.
    lens_magnitudes : dict
        The lens galaxy's magnitude in each band.
    lens_stellar_mass, lens_halo_mass : float, optional
        Of the lens galaxy [M_sun]. The halo mass is M200c.
    lens_concentration : float, optional
        c200c of the lens galaxy's halo. By default, the mean for its mass and redshift.
    lens_center : tuple of float
        Position of the lens galaxy [arcsec].
    galaxy_table : str or dict, optional
        A galaxy table from ``_01a_generate_galaxy_tables.py``, or the path to one.
    galaxy_table_area : float, optional
        Sky area the galaxy table covers [deg^2].
    z_source, einstein_radius : float, optional
        Redshift of the lensed source, and the lens's Einstein radius for it [arcsec]. Without them,
        the scene has no arcs for neighbors to stay away from.
    source_offset : float
        Distance of the source from the lens galaxy, in the source plane [arcsec].
    pad_arcsec : float
        Neighbors are drawn this far beyond each edge of the image, so that galaxies centered just
        outside it can still put light in it.
    """
    fov_arcsec: float
    bands: tuple
    z_lens: float
    cosmo: Any
    lens_magnitudes: dict = field(default_factory=dict)
    lens_stellar_mass: Optional[float] = None
    lens_halo_mass: Optional[float] = None
    lens_concentration: Optional[float] = None
    lens_center: tuple = (0., 0.)
    galaxy_table: Any = None
    galaxy_table_area: Optional[float] = None
    z_source: Optional[float] = None
    einstein_radius: Optional[float] = None
    source_offset: float = 0.
    pad_arcsec: float = 1.

    @classmethod
    def from_strong_lens(cls, strong_lens, fov_arcsec, bands, **kwargs):
        """Describe the scene around a ``StrongLens``.

        If the lens has a stellar mass but no halo mass, the halo mass is the mean for its stellar
        mass, so that the same lens always gives the same scene.

        Parameters
        ----------
        strong_lens : mejiro.strong_lens.StrongLens
            The lens.
        fov_arcsec : float
            Side of the image.
        bands : iterable of str
            Bands that every neighbor needs a magnitude in.
        **kwargs
            Any other :class:`Scene` parameters.
        """
        params = strong_lens.physical_params
        stellar_mass = params.get('lens_stellar_mass')
        halo_mass = params.get('main_halo_mass')
        if halo_mass is None and stellar_mass is not None:
            halo_mass = stellar_to_main_halo_mass(stellar_mass, strong_lens.z_lens, sample=False)
        light, source = strong_lens.kwargs_lens_light[0], strong_lens.kwargs_source[0]
        center = float(light.get('center_x', 0.)), float(light.get('center_y', 0.))
        return cls(
            fov_arcsec=fov_arcsec,
            bands=tuple(bands),
            z_lens=strong_lens.z_lens,
            cosmo=strong_lens.cosmo,
            lens_magnitudes=params.get('magnitudes', {}).get('lens', {}),
            lens_stellar_mass=stellar_mass,
            lens_halo_mass=halo_mass,
            lens_concentration=params.get('main_halo_concentration'),
            lens_center=center,
            z_source=strong_lens.z_source,
            einstein_radius=float(strong_lens.get_einstein_radius()),
            source_offset=float(np.hypot(source.get('center_x', 0.) - center[0],
                                         source.get('center_y', 0.) - center[1])),
            **kwargs,
        )

    @property
    def half_width(self):
        """Half the side of the square that neighbors are drawn in, padding included [arcsec]."""
        return self.fov_arcsec / 2 + self.pad_arcsec


class NeighborModel(ABC):
    """A way of choosing galaxies for a scene.

    A subclass says how many there are on average (:meth:`expected_number`) and what they're like
    (:meth:`sample`). The number in any one scene is a Poisson draw; override :meth:`draw` for
    something else.
    """
    uses_galaxy_table = False  # whether it needs Scene.galaxy_table

    @abstractmethod
    def expected_number(self, scene):
        """Mean number of neighbors in the scene, including its padding.

        That's before :func:`draw_neighbors` leaves out the ones that should distort the arcs.
        """

    @abstractmethod
    def sample(self, scene, number, rng):
        """Draw ``number`` neighbors.

        Parameters
        ----------
        scene : Scene
            The scene.
        number : int
            How many to draw. Can be zero.
        rng : numpy.random.Generator
            The only source of randomness, so that draws are reproducible.

        Returns
        -------
        astropy.table.Table
            One row per neighbor, with the columns in :data:`COLUMNS` (except ``model`` and
            ``shear``) and a ``mag_<band>`` column for each of ``scene.bands``.
        """

    def draw(self, scene, rng):
        """Draw this model's neighbors for one scene, as a table (see :meth:`sample`)."""
        return self.sample(scene, rng.poisson(self.expected_number(scene)), rng)


@dataclass
class Satellites(NeighborModel):
    """Satellites of the lens galaxy.

    **Number.** The satellites' stellar masses follow the conditional stellar mass function of van
    Uitert et al. 2016 (https://arxiv.org/abs/1601.06791, Eqs. 17 and 18): a power law, cut off
    near 0.56 times the central galaxy's stellar mass, whose normalization grows with halo mass.
    The defaults are their fit to satellites in rich GAMA groups (Table 3, with the centrals
    fixed). With the halo masses that SLHammocks gives the lenses, it also agrees with the number
    of satellites around massive early-type galaxies in COSMOS at 0.1 < z < 0.8 (Nierenberg et al.
    2012, https://arxiv.org/abs/1202.2125) down to about 5 magnitudes fainter than the host. It
    gives fewer than they find beyond that.

    **Positions.** They follow the halo's projected NFW profile.

    **Brightness and colors.** A satellite has the lens galaxy's mass-to-light ratio and its color,
    slightly bluer for fainter satellites and with some scatter. Both are a fraction of the lens
    galaxy's own color, so they apply coherently across the bands.

    **Shapes.** Sizes follow the size-mass relation of quiescent galaxies
    (:func:`quiescent_effective_radius`).

    Parameters
    ----------
    band : str
        The band ``mag_limit`` is in.
    mag_limit : float
        Faintest satellite to include.
    b0, b1 : float
        The normalization: log10(phi) = b0 + b1 log10(M_halo / 10^13 h^-1 M_sun).
    alpha : float
        Slope at low stellar mass.
    log_mass_min : float
        log10 of the lowest stellar mass [M_sun], however faint ``mag_limit`` is.
    color_tilt : float
        Fraction by which a satellite's colors are bluer than the lens galaxy's, per magnitude that
        it is fainter.
    color_scatter : float
        Scatter in the satellites' colors, as a fraction of the lens galaxy's. The default is about
        the scatter SkyPy's red galaxies have at a given redshift.
    """
    band: str
    mag_limit: float
    b0: float = 0.12
    b1: float = 0.71
    alpha: float = -1.03
    log_mass_min: float = 7.
    color_tilt: float = 0.02
    color_scatter: float = 0.07

    def expected_number(self, scene):
        _, cumulative = self._mass_function(scene)
        return cumulative[-1] * self._enclosed_in_square(scene)[1][-1]

    def sample(self, scene, number, rng):
        log_ratio, cumulative = self._mass_function(scene)
        log_ratio = np.interp(rng.random(number) * cumulative[-1], cumulative, log_ratio)
        stellar_mass = scene.lens_stellar_mass * 10 ** log_ratio

        # same mass-to-light ratio as the lens galaxy, in self.band
        contrast = -2.5 * log_ratio
        color_factor = 1 - self.color_tilt * contrast + rng.normal(0, self.color_scatter, number)
        reference = scene.lens_magnitudes[self.band]
        magnitudes = {
            f'mag_{band}': reference + contrast + (scene.lens_magnitudes[band] - reference) * color_factor
            for band in scene.bands
        }

        dx, dy = self._offsets(scene, number, rng)
        # the shape distribution SkyPy uses for red galaxies
        e1, e2, axis_ratio = random_ellipticity(rng.beta(1.4, 5.6, number), rng)
        z = np.full(number, scene.z_lens)
        return Table({
            'x': scene.lens_center[0] + dx,
            'y': scene.lens_center[1] + dy,
            'z': z,
            'lensed': np.zeros(number, dtype=bool),
            'R_sersic': quiescent_angular_size(stellar_mass, z, axis_ratio, scene.cosmo, rng),
            'n_sersic': quiescent_sersic_index(stellar_mass),
            'e1': e1,
            'e2': e2,
            'stellar_mass': stellar_mass,
            **magnitudes,
        })

    def _mass_function(self, scene):
        """log10(satellite / lens stellar mass), and the number of satellites below each value."""
        missing = [name for name in ('lens_stellar_mass', 'lens_halo_mass') if getattr(scene, name) is None]
        missing += [f'lens_magnitudes[{band!r}]' for band in {self.band, *scene.bands}
                    if band not in scene.lens_magnitudes]
        if missing:
            raise ValueError(f'Satellites needs the lens galaxy\'s {", ".join(sorted(missing))}')

        faintest = -0.4 * (self.mag_limit - scene.lens_magnitudes[self.band])
        lowest = max(faintest, self.log_mass_min - np.log10(scene.lens_stellar_mass))
        log_ratio = np.linspace(min(lowest, 0.), 0., 1000)  # no satellite outweighs the lens galaxy
        t = 10 ** log_ratio / 0.56
        density = np.log(10) * t ** (self.alpha + 1) * np.exp(-t ** 2)  # per dex
        cumulative = np.concatenate([[0.], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(log_ratio))])
        normalization = 10 ** (self.b0 + self.b1 * np.log10(scene.lens_halo_mass * scene.cosmo.h / 1e13))
        return log_ratio, normalization * cumulative

    @staticmethod
    def _halo(scene):
        """R200c [arcsec] and c200c of the lens galaxy's halo."""
        density = 200 * scene.cosmo.critical_density(scene.z_lens)
        radius = (3 * scene.lens_halo_mass * u.Msun / (4 * np.pi * density)) ** (1 / 3)
        concentration = scene.lens_concentration
        if concentration is None:
            # Duffy et al. 2008 (https://arxiv.org/abs/0804.2486), Table 1
            concentration = (5.71 * (scene.lens_halo_mass * scene.cosmo.h / 2e12) ** -0.084
                             * (1 + scene.z_lens) ** -0.47)
        r200 = (radius / scene.cosmo.angular_diameter_distance(scene.z_lens)).to_value(
            u.arcsec, equivalencies=u.dimensionless_angles())
        return r200, concentration

    def _enclosed(self, scene, radius):
        """Satellites within a projected radius [arcsec], relative to the number within R200c in 3D.

        The projection includes the halo's outskirts along the line of sight, so this reaches
        about 1.25 at R200c. There are none beyond that radius.
        """
        r200, concentration = self._halo(scene)
        x = np.minimum(radius, r200) / r200 * concentration
        return _projected_nfw(x) / (np.log(1 + concentration) - concentration / (1 + concentration))

    def _enclosed_in_square(self, scene):
        """Azimuths across one side of the square, and the satellites up to each, relative to the
        number within R200c in 3D. The last value is for the whole square."""
        phi = np.linspace(-np.pi / 4, np.pi / 4, 181)
        to_edge = self._enclosed(scene, scene.half_width / np.cos(phi))
        steps = (to_edge[1:] + to_edge[:-1]) / 2 / (len(phi) - 1)
        return phi, np.concatenate([[0.], np.cumsum(steps)])

    def _offsets(self, scene, number, rng):
        """Positions [arcsec] relative to the lens galaxy, within the square."""
        phi_grid, cumulative = self._enclosed_in_square(scene)
        phi = np.interp(rng.random(number) * cumulative[-1], cumulative, phi_grid)
        r200, _ = self._halo(scene)
        r_grid = np.concatenate([[0.], np.geomspace(1e-3, min(np.sqrt(2) * scene.half_width, r200), 500)])
        to_edge = self._enclosed(scene, scene.half_width / np.cos(phi))
        r = np.interp(rng.random(number) * to_edge, self._enclosed(scene, r_grid), r_grid)
        phi = phi + rng.integers(4, size=number) * np.pi / 2  # any of the four sides
        return r * np.cos(phi), r * np.sin(phi)


@dataclass
class FieldGalaxies(NeighborModel):
    """Unrelated galaxies along the line of sight, in front of the lens galaxy and behind it.

    They're drawn from a step 01a galaxy table, so their number per square arcminute, colors and
    redshifts are those of the SkyPy population that the lenses and sources come from. Positions
    are uniform: clustering isn't modeled.

    Blue galaxies keep the table's sizes and are exponential disks. For red ones, the table
    extrapolates a relation for bright galaxies, which makes faint ones point-like, so their sizes
    and Sersic indices are drawn as for :class:`Satellites`.

    Parameters
    ----------
    band : str
        The band the magnitude limits are in.
    mag_limit : float
        Faintest galaxy to include. The tables become incomplete at about 28 in the near infrared.
    mag_bright : float, optional
        Brightest galaxy to include. By default there's no limit.
    lens_background : bool
        Whether the lens galaxy deflects the light of the ones behind it. If so, positions are drawn
        in the source plane, and one that happens to be well aligned is multiply imaged.
    """
    band: str
    mag_limit: float
    mag_bright: Optional[float] = None
    lens_background: bool = True

    uses_galaxy_table = True

    def expected_number(self, scene):
        _, selected = self._select(scene)
        area = (2 * scene.half_width * u.arcsec) ** 2
        return len(selected) * (area / (scene.galaxy_table_area * u.deg ** 2)).to_value(u.dimensionless_unscaled)

    def sample(self, scene, number, rng):
        galaxies, selected = self._select(scene)
        rows = rng.choice(selected, number)
        galaxies = {name: column[rows].astype(float) for name, column in galaxies.items()}

        z = galaxies['z']
        e1, e2, axis_ratio = random_ellipticity(galaxies['ellipticity'], rng)
        red = galaxies['red'] == 1
        size = np.where(
            red,
            quiescent_angular_size(galaxies['stellar_mass'], z, axis_ratio, scene.cosmo, rng),
            galaxies['angular_size'],
        )
        return Table({
            'x': rng.uniform(-scene.half_width, scene.half_width, number),
            'y': rng.uniform(-scene.half_width, scene.half_width, number),
            'z': z,
            'lensed': (z > scene.z_lens) & self.lens_background,
            'R_sersic': size,
            'n_sersic': np.where(red, quiescent_sersic_index(galaxies['stellar_mass']), 1.),
            'e1': e1,
            'e2': e2,
            'stellar_mass': galaxies['stellar_mass'],
            **{f'mag_{band}': galaxies[f'mag_{band}'] for band in scene.bands},
        })

    def _select(self, scene):
        """The galaxy table's columns, and the rows within the magnitude limits."""
        if scene.galaxy_table is None or scene.galaxy_table_area is None:
            raise ValueError('FieldGalaxies needs the scene\'s galaxy_table and galaxy_table_area')
        if isinstance(scene.galaxy_table, dict):
            galaxies = _combine_red_and_blue(scene.galaxy_table)
        else:
            galaxies = _load_galaxy_table(scene.galaxy_table)
        magnitude = galaxies[f'mag_{self.band}']
        keep = magnitude < self.mag_limit
        if self.mag_bright is not None:
            keep &= magnitude > self.mag_bright
        return galaxies, np.flatnonzero(keep)


# Models that a config can refer to by a short name
MODELS = {
    'satellites': Satellites,
    'field': FieldGalaxies,
}


def build_models(specs):
    """Create neighbor models from a config's ``synthetic_image.neighbors``.

    Parameters
    ----------
    specs : list of dict or None
        One dict per model: ``model`` is a name in :data:`MODELS`, or ``package.module:ClassName``
        for a :class:`NeighborModel` defined elsewhere. The other items are its parameters.

    Returns
    -------
    list of NeighborModel
    """
    models = []
    for spec in specs or []:
        parameters = dict(spec)
        name = parameters.pop('model', None)
        if name in MODELS:
            cls = MODELS[name]
        elif isinstance(name, str) and ':' in name:
            module, _, class_name = name.partition(':')
            cls = getattr(importlib.import_module(module), class_name)
        else:
            raise ValueError(f'Unknown neighbor model {name!r} in {spec}: `model` must be one of '
                             f'{sorted(MODELS)}, or package.module:ClassName')
        models.append(cls(**parameters))
    return models


def draw_neighbors(models, scene, rng, max_shear=MAX_SHEAR):
    """Draw every model's neighbors for one scene, except any that should distort the arcs.

    Each model has its own random stream, so changing one doesn't change what the others draw.

    Parameters
    ----------
    models : list of NeighborModel
        The models.
    scene : Scene
        The scene.
    rng : numpy.random.Generator
        The source of randomness.
    max_shear : float or None
        Leave out neighbors that would shear the nearest arc by more than this if they had mass (see
        :func:`shear_on_arcs`). They aren't redrawn, so the rest of the scene is as crowded as it
        would be anyway. None keeps them all.

    Returns
    -------
    astropy.table.Table
        One row per neighbor: the columns in :data:`COLUMNS`, then ``mag_<band>`` for each of
        ``scene.bands``.
    """
    columns = [*COLUMNS, *(f'mag_{band}' for band in scene.bands)]
    tables = []
    for model, stream in zip(models, rng.spawn(len(models))):
        table = model.draw(scene, stream)
        table['model'] = np.full(len(table), type(model).__name__, dtype='U32')
        table['shear'] = shear_on_arcs(table, scene)
        if max_shear is not None:
            table = table[table['shear'] <= max_shear]
        tables.append(table[columns])
    if not tables:
        return Table(names=columns, dtype=['U32'] + [bool if name == 'lensed' else float for name in columns[1:]])
    return vstack(tables, metadata_conflicts='silent')


def shear_on_arcs(neighbors, scene):
    """Shear that each neighbor would add at the nearest arc, if it had mass.

    Each is taken to be a singular isothermal sphere, so its shear (and its convergence) at a
    distance d is its Einstein radius over 2d. That depends on where it is along the line of sight:
    a galaxy behind the source doesn't affect the arcs at all.

    The arcs are taken to fill the ring from the closest to the farthest image that an isothermal
    lens would make of the center of the source. For a neighbor between the lens galaxy and the
    source, both are compared in its own plane.

    Parameters
    ----------
    neighbors : astropy.table.Table
        Needs the columns ``x``, ``y``, ``z``, ``lensed`` and ``stellar_mass``.
    scene : Scene
        The scene.

    Returns
    -------
    numpy.ndarray
        One value per neighbor. Zeros if the scene has no lensed source.
    """
    if len(neighbors) == 0 or scene.einstein_radius is None:
        return np.zeros(len(neighbors))
    z = np.asarray(neighbors['z'], dtype=float)

    def lensing_efficiency(z_deflector, z_source):
        z_deflector = np.minimum(z_deflector, z_source)  # zero for a deflector behind the source
        return (scene.cosmo.angular_diameter_distance(z_deflector, z_source)
                / scene.cosmo.angular_diameter_distance(z_source)).value

    dispersion = velocity_dispersion(neighbors['stellar_mass']) * u.km / u.s
    einstein_radius = (4 * np.pi * (dispersion / c) ** 2).to_value(u.dimensionless_unscaled)
    einstein_radius *= u.rad.to(u.arcsec) * lensing_efficiency(z, scene.z_source)

    # the light rays converge from the ring's size at the lens galaxy to the source's
    deflected = np.where(neighbors['lensed'], lensing_efficiency(scene.z_lens, z)
                         / lensing_efficiency(scene.z_lens, scene.z_source), 0.)
    ring = scene.einstein_radius * (1 - deflected)
    inner, outer = np.abs(ring - scene.source_offset), ring + scene.source_offset
    r = np.hypot(neighbors['x'] - scene.lens_center[0], neighbors['y'] - scene.lens_center[1])
    distance = np.maximum(np.maximum(inner - r, r - outer), ARC_WIDTH)
    return np.asarray(einstein_radius / (2 * distance))


def velocity_dispersion(stellar_mass):
    """Velocity dispersion of quiescent galaxies [km/s].

    From Zahid et al. 2016 (https://arxiv.org/abs/1607.04275, Table 1), measured at 0.02 < z < 0.2.
    They find no evolution up to z = 0.7. Star-forming galaxies have less mass in their centers for
    the same stellar mass, so for them this is an upper limit.
    """
    ratio = np.asarray(stellar_mass, dtype=float) / 10 ** 10.26
    return 10 ** 2.073 * ratio ** np.where(ratio < 1, 0.403, 0.293)


def quiescent_effective_radius(stellar_mass, z):
    """Median half-light radius of quiescent galaxies, along the major axis [kpc].

    From Nedkova et al. 2021 (:data:`QUIESCENT_SIZES`), interpolated between their redshift bins.
    It flattens to 1 to 2 kpc for dwarfs. Outside the masses and redshifts they fitted, it's held
    at the nearest value.

    Parameters
    ----------
    stellar_mass, z : numpy.ndarray
        Stellar mass [M_sun] and redshift of each galaxy.
    """
    z_bins, alpha, beta, log_gamma, delta, log_mass_min = np.array(QUIESCENT_SIZES).T
    log_mass = np.log10(np.asarray(stellar_mass, dtype=float))[:, np.newaxis]
    log_mass = np.clip(log_mass, log_mass_min, QUIESCENT_SIZES_LOG_MASS_MAX)
    log_radius = log_gamma + alpha * log_mass + (beta - alpha) * np.log10(1 + 10 ** (log_mass - delta))
    return 10 ** np.array([np.interp(z_i, z_bins, row) for z_i, row in zip(z, log_radius)], dtype=float)


def quiescent_angular_size(stellar_mass, z, axis_ratio, cosmo, rng):
    """Circularized half-light radii of quiescent galaxies [arcsec], drawn with scatter."""
    if len(z) == 0:
        return np.zeros(0)  # astropy's distances don't accept empty arrays
    major_axis = quiescent_effective_radius(stellar_mass, z) * 10 ** rng.normal(0, SIZE_SCATTER, len(z))
    return major_axis * np.sqrt(axis_ratio) * cosmo.arcsec_per_kpc_proper(z).value


def quiescent_sersic_index(stellar_mass):
    """Sersic index of quiescent galaxies: 1 for dwarfs, rising to 4 for giants."""
    return np.interp(np.log10(stellar_mass), [8.5, 11.], [1., 4.])


def random_ellipticity(ellipticity, rng):
    """Orient galaxies at random.

    Parameters
    ----------
    ellipticity : numpy.ndarray
        SkyPy's ellipticity, (1 - q^2) / (1 + q^2) for an axis ratio q.
    rng : numpy.random.Generator
        The source of randomness.

    Returns
    -------
    tuple of numpy.ndarray
        lenstronomy's ``e1`` and ``e2``, and the axis ratio.
    """
    axis_ratio = np.sqrt((1 - ellipticity) / (1 + ellipticity))
    modulus = (1 - axis_ratio) / (1 + axis_ratio)
    phi = rng.uniform(0, np.pi, len(ellipticity))
    return modulus * np.cos(2 * phi), modulus * np.sin(2 * phi), axis_ratio


def _projected_nfw(x):
    """Mass of an NFW halo within a projected radius x = R / r_s, over 4 pi rho_s r_s^3."""
    x = np.clip(np.asarray(x, dtype=float), 1e-6, None)
    result = np.full_like(x, 1 + np.log(0.5))  # the value at x = 1
    inner, outer = x < 1, x > 1
    a, b = x[inner], x[outer]
    result[inner] = np.log(a / 2) + np.arccosh(1 / a) / np.sqrt(1 - a ** 2)
    result[outer] = np.log(b / 2) + np.arccos(1 / b) / np.sqrt(b ** 2 - 1)
    return result


def _combine_red_and_blue(galaxy_data):
    """A step 01a table's red and blue galaxies together, as a dict of arrays."""
    tables = galaxy_data['red_galaxies'], galaxy_data['blue_galaxies']
    names = [name for name in tables[0].colnames
             if name in ('z', 'ellipticity', 'stellar_mass') or name.startswith('mag_')]
    # float32, since every step 04 worker keeps these in memory
    columns = {name: np.concatenate([np.asarray(t[name], dtype=np.float32) for t in tables]) for name in names}
    columns['angular_size'] = np.concatenate(
        [u.Quantity(t['angular_size']).to_value(u.arcsec) for t in tables]).astype(np.float32)
    columns['red'] = np.repeat([True, False], [len(t) for t in tables])
    return columns


@lru_cache(maxsize=18)
def _load_galaxy_table(path):
    """Read a step 01a table, once per process.

    Reading one takes about a second, and step 04 goes back and forth between the tables of Roman's
    18 detectors. Each takes about 40 MB in memory for a 0.5 deg^2 survey area.
    """
    return _combine_red_and_blue(util.unpickle(path))
