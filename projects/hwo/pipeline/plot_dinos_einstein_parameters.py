"""Plot Dinos-I lens distances and enclosed Einstein masses."""

import argparse
from pathlib import Path
from textwrap import fill

import astropy.units as u
from astropy.constants import c, G
from astropy.cosmology import Planck18
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from tdpy.numerics import find_nearest_index


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = PROJECT_DIRECTORY / 'data' / 'dinos_i_tan_et_al_2024' / 'dinos_i.csv'
GPC_TO_AU = (1 * u.Gpc).to_value(u.AU)
PC_TO_AU = (1 * u.pc).to_value(u.AU)
DISTANCE_TICKS_AU = np.array([
    0.1, 1, PC_TO_AU, 1e3 * PC_TO_AU, 1e6 * PC_TO_AU,
    1e9 * PC_TO_AU, 3e9 * PC_TO_AU, 1e10 * PC_TO_AU,
])
DISTANCE_TICK_LABELS = [
    '0.1 AU', '1 AU', '1 pc', '1 kpc', '1 Mpc', '1 Gpc', '3 Gpc', '10 Gpc',
]
DEFAULT_OUTPUT_DIRECTORY = (
    Path(__file__).resolve().parents[5] / 'tansudaylan' / 'tdgu' / 'projects'
    / 'LSSTNearbyGalaxies' / 'visuals'
)
SURVEY_MARKERS = {'SLACS': 'o', 'BELLS': 's', 'SL2S': '^'}


def distance_axis_functions():
    """Join log distance below z=0.01 to linear redshift above it."""
    redshifts = np.concatenate(([0.], np.geomspace(1e-18, 20., 40001)))
    distances = Planck18.comoving_distance(redshifts).to_value(u.AU)  # [AU]
    transition = Planck18.comoving_distance(.01).to_value(u.AU)  # [AU]
    decades = np.log10(transition / .1)

    def forward(distance):
        distance = np.asarray(distance, dtype=float)
        positive = np.maximum(distance, np.finfo(float).tiny)
        nearby = .4 * (1. + np.log10(positive / transition) / decades)
        distant = .4 + .6 * (np.interp(positive, distances, redshifts) - .01) / 3.99
        return np.where(distance <= transition, nearby, distant)

    def inverse(coordinate):
        coordinate = np.asarray(coordinate, dtype=float)
        nearby = transition * 10. ** np.minimum((coordinate - .4) * decades / .4, 0.)
        distant = np.interp(.01 + (coordinate - .4) * 3.99 / .6, redshifts, distances)
        return np.where(coordinate <= .4, nearby, distant)

    return forward, inverse


def load_lens_parameters(catalog_path, cosmology=Planck18):
    print(f'Reading from {catalog_path}...')
    catalog = pd.read_csv(catalog_path)
    columns = ('theta_E', 'z_lens', 'z_source')
    for column in columns:
        catalog[column] = pd.to_numeric(catalog[column], errors='coerce')
    values = catalog[list(columns)].to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1)
    valid &= (catalog.theta_E > 0) & (catalog.z_lens > 0) & (catalog.z_source > catalog.z_lens)
    sample = catalog.loc[valid].copy()
    if sample.empty:
        raise ValueError('The catalog has no rows with valid Einstein radii and ordered redshifts.')

    lens_distance = cosmology.angular_diameter_distance(sample.z_lens).to_value(u.Gpc)  # [Gpc]
    source_distance = cosmology.angular_diameter_distance(sample.z_source).to_value(u.Gpc)  # [Gpc]
    lens_source_distance = cosmology.angular_diameter_distance(
        sample.z_lens, sample.z_source
    ).to_value(u.Gpc)  # [Gpc]
    lens_comoving_distance = cosmology.comoving_distance(sample.z_lens).to_value(u.Gpc)  # [Gpc]
    source_comoving_distance = cosmology.comoving_distance(sample.z_source).to_value(u.Gpc)  # [Gpc]
    mass = _einstein_mass_from_distances(sample.theta_E.to_numpy(), lens_distance, source_distance,
                                         lens_source_distance, distance_unit=u.Gpc)  # [Msun]
    sample['D_l_angular_diameter_Gpc'] = lens_distance
    sample['D_s_angular_diameter_Gpc'] = source_distance
    sample['D_ls_angular_diameter_Gpc'] = lens_source_distance
    sample['D_l_comoving_Gpc'] = lens_comoving_distance
    sample['D_s_comoving_Gpc'] = source_comoving_distance
    sample['D_l_comoving_AU'] = lens_comoving_distance * GPC_TO_AU  # [AU]
    sample['D_s_comoving_AU'] = source_comoving_distance * GPC_TO_AU  # [AU]
    sample['M_Einstein_Msun'] = mass
    return sample


def einstein_radius_arcsec(mass_msun, z_lens, z_source, cosmology=Planck18):
    mass, z_lens, z_source = np.broadcast_arrays(mass_msun, z_lens, z_source)
    radius = np.full(mass.shape, np.nan, dtype=float)
    valid = (mass > 0) & (z_lens > 0) & (z_source > z_lens)
    if not valid.any():
        return radius
    distance_lens = cosmology.angular_diameter_distance(z_lens[valid])
    distance_source = cosmology.angular_diameter_distance(z_source[valid])
    distance_between = cosmology.angular_diameter_distance(z_lens[valid], z_source[valid])
    theta_squared = (4 * G * mass[valid] * u.Msun / c**2
                     * distance_between / (distance_lens * distance_source))
    radius[valid] = np.sqrt(theta_squared.to_value(u.dimensionless_unscaled)) * u.rad.to(u.arcsec)
    return radius


def _einstein_mass_from_distances(theta_e_arcsec, distance_lens, distance_source, distance_between, *, distance_unit=1):
    theta_radians = (theta_e_arcsec * u.arcsec).to_value(u.rad)  # [rad]
    return (c**2 / (4 * G) * theta_radians**2
            * distance_lens * distance_source / distance_between * distance_unit).to_value(u.Msun)


def einstein_mass_msun(theta_e_arcsec, z_lens, z_source, cosmology=Planck18):
    distance_lens = cosmology.angular_diameter_distance(z_lens)
    distance_source = cosmology.angular_diameter_distance(z_source)
    distance_between = cosmology.angular_diameter_distance(z_lens, z_source)
    return _einstein_mass_from_distances(theta_e_arcsec, distance_lens, distance_source, distance_between)


def plot_parameter_space(sample, output_path, typefileplot='png'):
    if typefileplot not in {'png', 'pdf'}:
        raise ValueError("typefileplot must be 'png' or 'pdf'.")
    output_path = Path(output_path).with_suffix(f'.{typefileplot}')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    distance_forward, distance_inverse = distance_axis_functions()
    median_mass = sample.M_Einstein_Msun.median()
    median_lens_redshift = sample.z_lens.median()
    background_source_redshift = 9.0
    minimum_lens_distance_au = (0.1 * u.AU).to_value(u.AU)  # [AU]
    maximum_lens_redshift = 4.0
    maximum_lens_distance_au = Planck18.comoving_distance(maximum_lens_redshift).to_value(u.AU)  # [AU]
    minimum_source_distance_au = (1 * u.AU).to_value(u.AU)  # [AU]
    maximum_source_distance_au = sample.D_s_comoving_AU.max() * 1.1  # [AU]
    extreme_clusters = (
        ('MACS J0717.5+3745', 0.546, 60.0, 'X'),
        ('MACS J0600.1-2008', 0.433, 60.0, 'p'),
        ('PLCK G287.0+32.9', 0.383, 60.0, 'H'),
    )
    extreme_cluster_distances = np.array([
        Planck18.comoving_distance(redshift).to_value(u.AU)
        for _, redshift, _, _ in extreme_clusters
    ])
    extreme_cluster_masses = np.array([
        einstein_mass_msun(theta_e, redshift, 9.0)
        for _, redshift, theta_e, _ in extreme_clusters
    ])
    extreme_cluster_radii = np.array([theta_e for _, _, theta_e, _ in extreme_clusters])
    panels = (
        ('D_l_comoving_AU', 'D_s_comoving_AU',
         f'Lens vs source distance\n$M_E = {median_mass:.2g}\\ M_\\odot$',
         'Lens comoving distance from observer',
         'Source comoving distance from observer', 'distance-distance'),
        ('D_l_comoving_AU', 'M_Einstein_Msun',
         'Lens distance vs mass',
         'Lens comoving distance from observer',
         r'Mass [$M_\odot$]', 'lens-mass'),
        ('D_s_comoving_AU', 'M_Einstein_Msun',
         f'Source distance vs mass\n$z_l = {median_lens_redshift:.2f}$',
         'Source comoving distance from observer',
         r'Einstein enclosed mass [$M_\odot$]', 'source-mass'),
    )
    maximum_source_distance_au = max(sample.D_s_comoving_AU.max(), maximum_lens_distance_au)  # [AU]
    redshift_grid = np.concatenate(([0.0], np.geomspace(
        1e-18, max(background_source_redshift, sample.z_source.max()), 40001)))
    comoving_grid = Planck18.comoving_distance(redshift_grid).to_value(u.Gpc)

    def redshift_at_distance(distance_au):
        return np.interp(distance_au / GPC_TO_AU, comoving_grid, redshift_grid)

    background_fields = []
    panel_grids = []
    for x_column, y_column, _, _, _, geometry in panels:
        x_min = (minimum_lens_distance_au if x_column == 'D_l_comoving_AU'
                 else sample[x_column].min() * 0.9)
        x_max = sample[x_column].max()
        if x_column == 'D_l_comoving_AU':
            x_max = maximum_lens_distance_au
        else:
            x_max = maximum_source_distance_au
        x_values = distance_inverse(np.linspace(distance_forward(x_min), distance_forward(x_max), 720))
        if y_column == 'M_Einstein_Msun':
            minimum_mass = 0.1 if geometry == 'lens-mass' else 1.0  # [Msun]
            y_max = sample[y_column].max() * 1.5
            if geometry == 'lens-mass':
                y_max = max(y_max, extreme_cluster_masses.max()) * 10
            y_values = np.geomspace(min(minimum_mass, sample[y_column].min()), y_max, 160)
        elif geometry == 'distance-distance':
            y_values = np.geomspace(minimum_source_distance_au,
                                    maximum_source_distance_au, 180)
        else:
            y_values = np.linspace(sample[y_column].min(), sample[y_column].max(), 160)
        x_grid, y_grid = np.meshgrid(x_values, y_values)
        if geometry == 'distance-distance':
            lens_redshift_grid = redshift_at_distance(x_grid)
            source_redshift_grid = redshift_at_distance(y_grid)
            mass_grid = np.full_like(x_grid, median_mass)
        elif geometry == 'lens-mass':
            lens_redshift_grid = redshift_at_distance(x_grid)
            source_redshift_grid = np.full_like(x_grid, background_source_redshift)
            mass_grid = y_grid
        else:
            lens_redshift_grid = np.full_like(x_grid, median_lens_redshift)
            source_redshift_grid = redshift_at_distance(x_grid)
            mass_grid = y_grid
        field = einstein_radius_arcsec(
            mass_grid, lens_redshift_grid, source_redshift_grid
        )
        if geometry == 'lens-mass' and not (np.isfinite(field).all() and np.all(field > 0)):
            raise ValueError('The lens-mass background must be finite and positive over the full grid.')
        background_fields.append(field)
        panel_grids.append((x_grid, y_grid))

    finite_radii = [sample.theta_E.to_numpy(), extreme_cluster_radii]
    finite_radii.extend(field[np.isfinite(field)] for field in background_fields)
    norm = LogNorm(vmin=min(values[values > 0].min() for values in finite_radii),
                   vmax=max(values.max() for values in finite_radii))
    output_paths = []
    for panel, grid, background in zip(panels, panel_grids, background_fields):
        x_column, y_column, title, x_label, y_label, geometry = panel
        figure, axis = plt.subplots(figsize=(10, 8))
        figure.subplots_adjust(left=0.13, right=0.85, bottom=0.24,
                               top=0.81 if geometry == 'lens-mass' else 0.86)
        x_grid, y_grid = grid
        background_artist = axis.pcolormesh(x_grid, y_grid, np.ma.masked_invalid(background), cmap='viridis',
                        norm=norm, shading='auto', rasterized=True, zorder=0)
        axis.set_xscale('function', functions=(distance_forward, distance_inverse))
        axis.minorticks_off()
        if x_column == 'D_l_comoving_AU':
            axis.set_xlim(minimum_lens_distance_au, maximum_lens_distance_au)
            axis.axvline(Planck18.comoving_distance(0.01).to_value(u.AU),
                         color='black', linestyle='--', linewidth=0.8, zorder=2)
        if x_column == 'D_l_comoving_AU' and y_column != 'M_Einstein_Msun':
            axis.text(1.0, 0.06, 'Sun', transform=axis.get_xaxis_transform(),
                      ha='center', va='bottom', fontsize=8,
                      bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': 0.85, 'pad': 1})
        if x_column == 'D_s_comoving_AU':
            axis.set_xlim(x_grid.min(), maximum_source_distance_au)
        x_tick_mask = ((DISTANCE_TICKS_AU >= axis.get_xlim()[0])
                       & (DISTANCE_TICKS_AU <= axis.get_xlim()[1]))
        if x_column == 'D_l_comoving_AU':
            x_tick_mask &= ~np.isclose(DISTANCE_TICKS_AU, 3e9 * PC_TO_AU)
            x_tick_mask |= np.isclose(DISTANCE_TICKS_AU, 1.0)
        x_tick_values = DISTANCE_TICKS_AU[x_tick_mask]
        x_tick_labels = np.asarray(DISTANCE_TICK_LABELS)[x_tick_mask].copy()
        if x_column == 'D_l_comoving_AU':
            x_tick_labels[np.isclose(x_tick_values, minimum_lens_distance_au)] = ''
            x_tick_labels[np.isclose(x_tick_values, 1.0)] = '1 AU'
        axis.set_xticks(DISTANCE_TICKS_AU[x_tick_mask],
                        labels=x_tick_labels)
        if geometry == 'lens-mass':
            axis.set_xticks(np.concatenate((x_tick_values, np.array([3, 5, 7]) * GPC_TO_AU)),
                            labels=[*x_tick_labels, '3 Gpc', '5 Gpc', '7 Gpc'])
        for survey, marker in SURVEY_MARKERS.items():
            rows = sample[sample.Survey == survey]
            if rows.empty:
                continue
            axis.scatter(rows[x_column], rows[y_column], c=rows.theta_E,
                cmap='viridis', norm=norm, marker=marker, s=35, edgecolors='black',
                linewidths=0.35, alpha=0.95, label=survey, zorder=3)
        if y_column == 'D_s_comoving_AU':
            axis.set_ylim(minimum_source_distance_au, maximum_source_distance_au)
            axis.set_yscale('log')
            y_tick_mask = ((DISTANCE_TICKS_AU >= axis.get_ylim()[0])
                           & (DISTANCE_TICKS_AU <= axis.get_ylim()[1]))
            y_tick_mask &= ~np.isclose(DISTANCE_TICKS_AU, 3e9 * PC_TO_AU)
            axis.set_yticks(DISTANCE_TICKS_AU[y_tick_mask],
                            labels=np.asarray(DISTANCE_TICK_LABELS)[y_tick_mask])
        if y_column == 'M_Einstein_Msun':
            axis.set_yscale('log')
        if x_column == 'D_l_comoving_AU' and y_column == 'M_Einstein_Msun':
            for (_, _, _, marker), distance_au, mass, theta_e in zip(
                extreme_clusters, extreme_cluster_distances,
                extreme_cluster_masses, extreme_cluster_radii,
            ):
                axis.scatter(distance_au, mass, c=[theta_e], cmap='viridis', norm=norm,
                             marker=marker, s=95, edgecolors='black', linewidths=0.8,
                             zorder=6)
            contour_levels = np.array([0.01, 0.1, 1, 10, 100, 1000])
            contour_levels = contour_levels[
                (contour_levels > np.nanmin(background))
                & (contour_levels < np.nanmax(background))
            ]
            contour_redshifts = redshift_at_distance(x_grid[0])
            contour_labels = []
            for level, label_coordinate in zip(contour_levels, np.linspace(.45, .9, len(contour_levels))):
                contour_mass = einstein_mass_msun(level, contour_redshifts, background_source_redshift)
                visible = (contour_mass >= y_grid.min()) & (contour_mass <= y_grid.max())
                contour_line, = axis.plot(x_grid[0], np.where(visible, contour_mass, np.nan), color='white',
                          linewidth=1.1, alpha=.85, zorder=2, gid=f'einstein-contour-{level:g}')
                indices = np.flatnonzero(visible & (contour_mass > y_grid.min() * 2.)
                                                      & (contour_mass < y_grid.max()
                                                          / (10. if level == contour_levels[-1] else 2.)))
                if indices.size:
                    index = indices[find_nearest_index(distance_forward(x_grid[0, indices]), label_coordinate)]
                    label = axis.text(x_grid[0, index], contour_mass[index], f'{level:g}"',
                                      color='white', fontsize=8, ha='center', va='center',
                                      rotation_mode='anchor', clip_on=True,
                                      gid=f'einstein-contour-label-{level:g}')
                    contour_labels.append((contour_line, label, index))
        if x_column == 'D_l_comoving_AU' and y_column == 'M_Einstein_Msun':
            comparison_objects = (
                ('Sun', 1.0, 1.0, '*', (6, 6)),  # [Msun, AU]
                ('Sirius B', 1.018, PC_TO_AU / 0.3789, 'v', (6, 6)),  # [Msun, AU], Bond et al. (2017)
                ('LAWD 37', 0.56, 4.6 * PC_TO_AU, 'v', (-75, 25)),  # [Msun, AU]
                ('Stein 2051 B', 0.675, (17 * u.lyr).to_value(u.AU), 'v', (35, 25)),  # [Msun, AU]
                ('Proxima Cen', 0.150, 1.3 * PC_TO_AU, 'h', (10, 8)),  # [Msun, AU]
                ('OGLE-2011-BLG-0462', 7.15, 1.52e3 * PC_TO_AU, '^', (8, 8)),  # [Msun, AU]
                (r'$\omega$ Cen', 4.0e4, 5.2 * 1e3 * PC_TO_AU, 'D', (-45, -14)),
                ('G1', 1.8e4, 770 * 1e3 * PC_TO_AU, 'D', (5, -12)),
                ('GW150914', 62, Planck18.comoving_distance(0.09).to_value(u.AU), '^', (6, 6)),
                ('Sgr A*', 4.3e6, 8.2 * 1e3 * PC_TO_AU, 'P', (6, 6)),
                ('M87*', 6.5e9, 16.8 * 1e6 * PC_TO_AU, 'P', (6, 6)),
            )
            for name, mass, distance_au, marker, offset in comparison_objects:
                lens_redshift = redshift_at_distance(distance_au)
                theta_e = einstein_radius_arcsec(
                    np.array([mass]), np.array([lens_redshift]),
                    np.array([background_source_redshift]),
                )[0]
                axis.scatter(distance_au, mass, c=[theta_e], cmap='viridis', norm=norm,
                             marker=marker, s=80, edgecolors='black', linewidths=0.8,
                             zorder=5)
                axis.annotate(name, (distance_au, mass), xytext=offset,
                              textcoords='offset points', fontsize=8,
                              arrowprops=dict(arrowstyle='-', color='black', linewidth=.5)
                              if name in {'LAWD 37', 'Stein 2051 B'} else None)
            subhalo_distance_kpc = np.linalg.norm([7.43 - 8.2, 0.38, 0.21])  # [kpc]
            subhalo_distance_au = subhalo_distance_kpc * 1e3 * PC_TO_AU  # [AU]
            subhalo_mass = 2.45e7  # [Msun]
            candidate = axis.errorbar(
                subhalo_distance_au, subhalo_mass, yerr=[[0.96e7], [1.07e7]],
                fmt='s', markerfacecolor='none', markeredgecolor='black',
                ecolor='black', markersize=8, capsize=3, linewidth=.8, zorder=6,
            )
            candidate.lines[0].set_gid('pulsar-timing-dm-candidate')
            axis.annotate('Pulsar-timing DM candidate', (subhalo_distance_au, subhalo_mass),
                          xytext=(10, 22), textcoords='offset points', fontsize=8,
                          arrowprops=dict(arrowstyle='-', color='black', linewidth=.5))
            distant_lenses = (
                ('IRC 0218 lens', 1.62, 1.8e11, .38, (10, -22)),
                ('J1721+8842 far lens', 1.885, 2.31e11, .359, (20, 25)),
            )
            for name, redshift, mass, theta_e, offset in distant_lenses:
                distance_au = Planck18.comoving_distance(redshift).to_value(u.AU)  # [AU]
                axis.scatter(distance_au, mass, c=[theta_e], cmap='viridis', norm=norm,
                             marker='>', s=100, edgecolors='black', linewidths=.9, zorder=6,
                             gid=f'distant-lens-{redshift:g}')
                axis.annotate(name, (distance_au, mass), xytext=offset,
                              textcoords='offset points', fontsize=8,
                              arrowprops=dict(arrowstyle='-', color='black', linewidth=.5))
            axis.set_ylim(bottom=0.1)  # [Msun]
            axis.set_ylim(top=y_grid.max())
            axis.text(.98, .03, r'$z_s=9$', transform=axis.transAxes, ha='right', color='white')
        axis.set(xlabel=x_label, ylabel=y_label)
        axis.xaxis.label.set_size(10)
        axis.yaxis.label.set_size(10)
        axis.tick_params(labelsize=9)
        axis.grid(False)

        redshift_axis = axis.twiny()
        redshift_axis.set_xscale('function', functions=(distance_forward, distance_inverse))
        redshift_axis.set_xlim(axis.get_xlim())
        redshift_ticks = np.array(
            [0.2, 1, 2, 3, 4, 5] if x_column == 'D_s_comoving_AU'
            else [0.01, 1, 2, 3, maximum_lens_redshift]
        )
        redshift_distances = Planck18.comoving_distance(redshift_ticks).to_value(u.AU)  # [AU]
        visible = ((redshift_distances >= axis.get_xlim()[0])
                   & (redshift_distances <= axis.get_xlim()[1]))
        redshift_axis.set_xticks(redshift_distances[visible], labels=[
            f'{value:g}'
            for value in redshift_ticks[visible]
        ])
        redshift_axis.minorticks_off()
        redshift_axis.set_xlabel(
            r'Source redshift $z_s$' if x_column == 'D_s_comoving_AU'
            else r'Lens redshift $z_l$', fontsize=10,
        )
        redshift_axis.tick_params(labelsize=9)
        redshift_axis.grid(False)

        handles = [Line2D([], [], color='black', marker=marker, linestyle='none',
                          markerfacecolor='white', label=survey)
                   for survey, marker in SURVEY_MARKERS.items() if survey in set(sample.Survey)]
        caption = (f'Dinos-I lens models (Tan et al. 2024), {len(sample)} systems. '
                   'Dinos-I marker colors show catalog Einstein radii. Background colors show '
                   'the point-mass prediction in Planck18 cosmology. ')
        if geometry == 'lens-mass':
            handles.extend(Line2D([], [], color='black', marker=marker, linestyle='none',
                                  markerfacecolor='white', label=label)
                           for marker, label in [('*', 'Sun'), ('v', 'White dwarfs (Bond+2017, Sahu+2017, McGill+2023)'),
                                                 ('h', 'Proxima Cen (Zurlo et al. 2018)'),
                                                 ('s', 'DM candidate (Chakrabarti et al. 2025)'),
                                                 ('>', 'High-z lenses (Wong+2014, Dux+2025)'),
                                                 ('D', 'IMBH candidates'),
                                                 ('^', 'Stellar BHs (Abbott+2016, Sahu+2025)'), ('P', 'SMBHs')])
            handles.extend(Line2D([], [], color='black', marker=marker, linestyle='none',
                                  markerfacecolor='white', label=name)
                           for name, _, _, marker in extreme_clusters)
            caption += (f'Background and analytic constant-angle contours use z_s={background_source_redshift:g}. '
                        'Dinos-I markers retain their own source redshifts. Nearby-object colors use z_s=9. '
                        'Measured microlenses include LAWD 37 (0.56 solar masses, 4.6 pc, McGill et al. 2023), '
                        'Stein 2051 B (0.675 solar masses, Sahu et al. 2017, distance ~17 light-years, NASA/ESA 2017), '
                        'Proxima Cen (0.150 solar masses, 1.3 pc, Zurlo et al. 2018), and '
                        'OGLE-2011-BLG-0462 (7.15 solar masses, 1.52 kpc, Sahu et al. 2025). '
                        'Masses are published central estimates. Colors use the common source distance, '
                        'not each observed event geometry or its maximum astrometric deflection. '
                        'The open square is the tentative pulsar-timing dark-mass candidate '
                        '(Chakrabarti, Chang, Profumo & Craig 2025, arXiv:2507.16932v3), '
                        'using its compact-object fit of 2.45 (+1.07/-0.96) x 10^7 solar masses. '
                        'Its ~0.88 kpc distance is derived from Galactocentric (7.43, 0.38, 0.21) kpc '
                        'assuming the Sun at (8.2, 0, 0) kpc. This is not a lensing detection. '
                        'No Einstein-radius color is assigned because its density profile is unconstrained '
                        'and an extended subhalo need not follow the point-mass contours. '
                        'High-redshift deflectors with spectroscopic redshifts include IRC 0218 '
                        '(z_l=1.62, z_s=2.26, 0.38 arcsec, 1.8 x 10^11 solar masses, Wong et al. 2014) '
                        'and the farther deflector in J1721+8842 '
                        '(z_l=1.885, z_s=2.382, 0.359 arcsec, 2.31 x 10^11 solar masses, Dux et al. 2025). '
                        'Their colors show published Einstein radii for their actual source redshifts, '
                        'and their masses are published enclosed masses, not total halo masses. '
                        'J1721+8842 requires a two-lens-plane model, unlike the single-plane background. '
                        'Full-grid colors include formal weak-deflection extrapolations for extreme nearby, '
                        'compact high-mass lenses. The solar Einstein ring lies inside the opaque solar disk. '
                        'IMBH candidates use Noyola et al. (2008), Harris (2010), and Gebhardt et al. (2005). '
                        'GW150914 uses Abbott et al. (2016). SMBHs use GRAVITY Collaboration (2022), '
                        'EHT Collaboration (2019), and Blakeslee et al. (2009). '
                        'Clusters use the VENUS (2026) approximate 60 arcsec values at z_s=9 '
                        'and circular-equivalent enclosed masses. ')
        elif geometry == 'distance-distance':
            caption += f'The background fixes mass at {median_mass:.2g} solar masses. '
        else:
            caption += f'The background fixes lens redshift at {median_lens_redshift:.2f}. '
        if geometry != 'lens-mass':
            caption += 'White regions have the source at or in front of the lens. '
        caption += ('Horizontal scaling changes from log distance to linear redshift at z=0.01. '
                    'Top-axis redshifts are cosmological distance equivalents for nearby objects.')
        figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .98),
                      ncol=3, fancybox=True, framealpha=1., fontsize=8)
        colorbar = figure.colorbar(background_artist, ax=axis, pad=.03, fraction=.045)
        colorbar.set_label(r'Einstein radius $\theta_E$ [arcsec]')
        figure.text(.12, .12, fill(caption, width=105), ha='left', va='top', fontsize=8)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        if geometry == 'lens-mass':
            for contour_line, label, index in contour_labels:
                distances, masses = contour_line.get_data()
                screen_points = axis.transData.transform(np.column_stack((distances, masses)))
                direction = screen_points[index + 1] - screen_points[index - 1]
                label.set_rotation(np.degrees(np.arctan2(direction[1], direction[0])))
                text_width, _, _ = renderer.get_text_width_height_descent(
                    label.get_text(), label.get_fontproperties(), ismath=False,
                )
                segment_lengths = np.linalg.norm(np.diff(screen_points, axis=0), axis=1)
                curve_distance = np.concatenate(([0.], np.cumsum(np.nan_to_num(segment_lengths))))
                gap = np.abs(curve_distance - curve_distance[index]) < text_width / 2. + 3.
                contour_line.set_ydata(np.where(gap, np.nan, masses))
        for tick_axis in (axis, redshift_axis):
            previous_right = -np.inf
            for label in tick_axis.get_xticklabels():
                if not label.get_text():
                    continue
                bounds = label.get_window_extent(renderer)
                if bounds.x0 < previous_right + 6:
                    label.set_visible(False)
                else:
                    previous_right = bounds.x1
        panel_path = output_path.with_name(output_path.stem + '_' + geometry.replace('-', '_') + output_path.suffix)
        print(f'Writing to {panel_path}...')
        figure.savefig(panel_path, dpi=300 if typefileplot == 'png' else None, bbox_inches='tight')
        plt.close(figure)
        output_paths.append(panel_path)
    return tuple(output_paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    parser.add_argument('--output-directory', type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument('--typefileplot', choices=['png', 'pdf'], default='png')
    arguments = parser.parse_args()
    sample = load_lens_parameters(arguments.catalog)
    output = arguments.output_directory / f'dinos_einstein_mass_distance.{arguments.typefileplot}'
    plot_parameter_space(sample, output, arguments.typefileplot)
    derived_path = arguments.output_directory / 'dinos_einstein_mass_distance.csv'
    print(f'Writing to {derived_path}...')
    sample.to_csv(derived_path, index=False)


if __name__ == '__main__':
    main()