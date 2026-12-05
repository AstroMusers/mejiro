import json
import logging
import os
import numpy as np
import time
import warnings
from copy import deepcopy
from inspect import Parameter, signature
from mejiro.lensing import get_backend, validate_backend
from tdpy.numerics import quadrature_pair

logger = logging.getLogger(__name__)

from mejiro.utils import util

# Version 3 records the backend; versions 1 and 2 remain readable. Version 1
# predates the oversample field and describes detector-resolution data.
LIGHTWEIGHT_SCHEMA_VERSION = 3
SUPPORTED_LIGHTWEIGHT_SCHEMA_VERSIONS = (1, 2, 3)


class SyntheticImage:

    # Class-level default so SyntheticImages pickled before ``oversample`` existed still
    # answer it (and the native_* properties below); __init__ sets it per instance.
    oversample = 1
    backend = 'lenstronomy'

    DEFAULT_KWARGS_NUMERICS = {
        'supersampling_factor': 5,  # super sampling factor of (partial) high resolution ray-tracing
        'compute_mode': 'regular',  # 'regular' or 'adaptive'
        'supersampling_convolution': True,  # bool, if True, performs the supersampled convolution (either on regular or adaptive grid)
        'supersampling_kernel_size': None,  # size of the higher resolution kernel region (can be smaller than the original kernel). None leads to use the full size
        'flux_evaluate_indexes': None,  # bool mask, if None, it will evaluate all (sub) pixels
        'supersampled_indexes': None,  # bool mask of pixels to be computed in supersampled grid (only for adaptive mode)
        'compute_indexes': None,  # bool mask of pixels to be computed the PSF response (flux being added to). Only used for adaptive mode and can be set =likelihood mask.
        'point_source_supersampling_factor': 5,
    }
    DEFAULT_KWARGS_PSF = {
        'psf_type': 'NONE'
    }

    def __init__(self, 
                 strong_lens,
                 instrument,
                 band,
                 fov_arcsec=5,
                 instrument_params={},
                 kwargs_numerics={},
                 kwargs_psf={},
                 pieces=False,
                 deflector_only=False,
                 oversample=1,
                 backend=None,
                 ):
        """
        Initialize a SyntheticImage object.

        Parameters
        ----------
        strong_lens : StrongLens
            The strong lens system.
        instrument : Instrument
            The instrument object, e.g., Roman()
        band : str
            The photometric band to simulate.
        fov_arcsec : float, optional
            Field of view in arcseconds. Default is 5.
        instrument_params : dict, optional
            Instrument-specific parameters. If not provided, defaults are used.
        kwargs_numerics : dict, optional
            Numerical settings for image simulation. If not provided, defaults are used.
        kwargs_psf : dict, optional
            PSF settings for image simulation. If not provided, defaults are used.
        pieces : bool, optional
            If True, computes and stores lens/source surface brightness separately.
        deflector_only : bool, optional
            If True, renders only the deflector (lens galaxy) light: the source and
            any point sources are not added, and the mass model is unused (it only
            ray-shoots the source). The resulting ``data`` is a plain galaxy image,
            equivalent to the ``lens_surface_brightness`` piece. Default is False.
        oversample : int, optional
            Render on a grid ``oversample`` times finer than the instrument's detector
            pixel scale. Must be odd so the oversampled grid stays centered on the
            native one (``num_pix`` is odd, so ``num_pix * oversample`` is odd too, and
            each native pixel maps to a whole ``oversample x oversample`` block).
            Default 1, i.e. render at the detector pixel scale.

            At ``oversample > 1`` the detector pixel integral has NOT been applied:
            ``data`` is the PSF-convolved scene sampled at ``pixel_scale``, and the
            consumer is responsible for binning ``oversample x oversample`` blocks down
            to detector pixels. ``_05_romanisim`` does exactly that, at each dither's
            true sub-pixel phase (see ``bin_to_native`` there). This also requires
            ``kwargs_psf`` to carry a kernel at the *oversampled* resolution with
            ``point_source_supersampling_factor == 1`` so lenstronomy does not degrade
            it -- see ``mejiro.utils.lenstronomy_util.get_pixel_psf_kwargs``.
        backend : str or None, optional
            'lenstronomy' or 'chalcedon'. None follows strong_lens.backend.
            A different selection copies the lens rather than mutating it.

        Raises
        ------
        ValueError
            If the specified band is not valid for the instrument, if ``oversample``
            is not a positive odd integer, or if ``oversample > 1`` is combined with a
            PSF kernel lenstronomy would degrade.

        Notes
        -----
        - The selected Lenstronomy or Chalcedon backend supplies ray shooting and convolution.
        - Magnitudes are converted to the selected light-profile amplitudes if not already provided.
        - The pixel grid is set up to ensure an odd number of pixels per side.
        - Adaptive supersampling grid is built if requested.
                - ``self.data`` is in **counts/sec per rendered pixel** from the selected
                    ``ImageModel.image()``. Multiply by exposure time to get counts before passing
          to a detector-effects engine.
        """
        start = time.time()
        selected_backend = validate_backend(strong_lens.backend if backend is None else backend)
        if selected_backend != 'chalcedon' and strong_lens.has_distinct_source_planes and not deflector_only:
            raise NotImplementedError('Distinct source planes require the Chalcedon backend')
        if selected_backend != strong_lens.backend:
            strong_lens = deepcopy(strong_lens)
            strong_lens.backend = selected_backend
            strong_lens.lens_cosmo = None
            if strong_lens.lens_model_macromodel is not None:
                strong_lens.lens_model_macromodel = get_backend(selected_backend).LensModel(
                    strong_lens.lens_model_list_macromodel, z_lens=strong_lens.z_lens,
                    z_source=strong_lens.z_source, lens_redshift_list=strong_lens.lens_redshift_list_macromodel,
                    cosmo=strong_lens.cosmo,
                    multi_plane=(len(set(strong_lens.lens_redshift_list_macromodel)) > 1
                                 or selected_backend == 'chalcedon' and strong_lens.has_distinct_source_planes),
                )
        backend_models = get_backend(selected_backend)
        if selected_backend == 'chalcedon' and strong_lens.has_distinct_source_planes:
            parameters = signature(backend_models.ImageModel).parameters
            if ('source_redshift_list' not in parameters
                    and not any(parameter.kind == Parameter.VAR_KEYWORD for parameter in parameters.values())):
                raise ImportError('Distinct source planes require Chalcedon ImageModel(source_redshift_list=...)')
        Coordinates, PixelGrid = backend_models.Coordinates, backend_models.PixelGrid
        PSF, ImageModel = backend_models.PSF, backend_models.ImageModel
        data_util, lensing_util = backend_models.data_util, backend_models.util
        self.backend = selected_backend

        # check band is valid for instrument
        if band not in instrument.bands:
            raise ValueError(f'Band "{band}" not valid for instrument {instrument.name}')

        if not isinstance(oversample, (int, np.integer)) or oversample < 1 or oversample % 2 == 0:
            raise ValueError(f'oversample must be a positive odd integer, got {oversample!r}')
        oversample = int(oversample)

        # set up instrument params 
        if not instrument_params:
            instrument_params = instrument.default_params()
        else:
            instrument_params = instrument.validate_instrument_params(instrument_params)
        
        # set up attributes
        self.strong_lens = strong_lens
        self.instrument = instrument
        self.instrument_name = instrument.name
        self.instrument_params = instrument_params
        self.band = band
        self.fov_arcsec = fov_arcsec
        self.pieces = pieces
        self.deflector_only = deflector_only
        self.oversample = oversample

        # calculate size of scene. The native (detector) grid is sized first and the
        # oversampled grid derived from it, NOT sized directly at the finer scale:
        # set_odd_num_pix(10.01, 0.022) is 457, which is not 5 * set_odd_num_pix(10.01, 0.11)
        # = 455. Downstream binning requires num_pix to be an exact multiple of oversample.
        native_pixel_scale = instrument.get_pixel_scale(self.band).value  # an Astropy Quantity with units arcsec / pix
        native_num_pix = util.set_odd_num_pix(self.fov_arcsec, native_pixel_scale)  # make sure that final image will have odd number of pixels on a side
        self.pixel_scale = native_pixel_scale / oversample
        self.num_pix = native_num_pix * oversample
        self.fov_arcsec = native_num_pix * native_pixel_scale  # adjust fov (may differ from user-provided input)
        logger.info(f'Scene size: {self.fov_arcsec} arcsec, {self.num_pix} pixels at pixel scale {self.pixel_scale} arcsec/pix')

        if oversample > 1 and kwargs_psf.get('psf_type') == 'PIXEL' \
                and kwargs_psf.get('point_source_supersampling_factor', 1) != 1:
            # lenstronomy would box-average the kernel down to `pixel_scale`, folding a
            # pixel response into it that the oversampled grid has not applied yet.
            raise ValueError(
                f'oversample={oversample} requires a PSF kernel already at the oversampled '
                f'resolution with point_source_supersampling_factor=1, got '
                f'{kwargs_psf["point_source_supersampling_factor"]}. Build kwargs_psf with '
                f'get_pixel_psf_kwargs(..., degrade=False).'
            )

        # set up pixel grid and coordinates
        x, y, self.ra_at_xy_0, self.dec_at_xy_0, x_at_radec_0, y_at_radec_0, self.Mpix2coord, self.Mcoord2pix = (
            lensing_util.make_grid_with_coordtransform(
                self.num_pix,
                self.pixel_scale,
                subgrid_res=1,
                left_lower=False,
                inverse=False))
        kwargs_pixel = {
            'nx': self.num_pix,
            'ny': self.num_pix,
            'ra_at_xy_0': self.ra_at_xy_0,
            'dec_at_xy_0': self.dec_at_xy_0,
            'transform_pix2angle': self.Mpix2coord
        }
        self.pixel_grid = PixelGrid(**kwargs_pixel)
        self.coords = Coordinates(self.Mpix2coord, self.ra_at_xy_0, self.dec_at_xy_0)

        # check if lenstronomy amplitudes are provided
        amps_provided = self.strong_lens.validate_light_models()

        # update band-specific source image if available (e.g. COSMOS_WEB).
        source_images = self.strong_lens.kwargs_params.get('source_images')
        if source_images and self.band in source_images:
            self.strong_lens.kwargs_source[0]['image'] = source_images[self.band]

        # if not provided, convert magnitudes to lenstronomy amplitudes
        if not amps_provided:
            # retrieve zero-point magnitude
            if instrument.name == 'Roman':
                self.magnitude_zeropoint = instrument.get_zeropoint_magnitude(self.band,
                                                                                    self.instrument_params['detector'])
            else:
                self.magnitude_zeropoint = instrument.get_zeropoint_magnitude(self.band)

            # retrieve lens and source magnitudes
            lens_magnitude = self.strong_lens.get_lens_magnitude(self.band)
            source_magnitude = self.strong_lens.get_source_magnitude(self.band)

            # overwrite the magnitudes in kwargs_lens_light and kwargs_source
            self.strong_lens.kwargs_lens_light[0]['magnitude'] = lens_magnitude
            self.strong_lens.kwargs_source[0]['magnitude'] = source_magnitude

            # convert magnitudes to lenstronomy amplitudes
            self.strong_lens.kwargs_lens_light = data_util.magnitude2amplitude(light_model_class=self.strong_lens.lens_light_model,
                                                                  kwargs_light_mag=self.strong_lens.kwargs_lens_light,
                                                                  magnitude_zero_point=self.magnitude_zeropoint)
            self.strong_lens.kwargs_source = data_util.magnitude2amplitude(light_model_class=self.strong_lens.source_light_model,
                                                                  kwargs_light_mag=self.strong_lens.kwargs_source,
                                                                  magnitude_zero_point=self.magnitude_zeropoint)

            # convert point source magnitudes to amplitudes if present
            if self.strong_lens.kwargs_ps:
                for ps_kwargs in self.strong_lens.kwargs_ps:
                    if 'magnitude' in ps_kwargs:
                        ps_kwargs['point_amp'] = [
                            data_util.magnitude2cps(mag, self.magnitude_zeropoint)
                            for mag in ps_kwargs['magnitude']
                        ]
                        del ps_kwargs['magnitude']
        else:
            self.magnitude_zeropoint = None
            
        # set kwargs_numerics
        if not kwargs_numerics:
            kwargs_numerics = SyntheticImage.DEFAULT_KWARGS_NUMERICS
        elif 'compute_mode' not in kwargs_numerics:
            kwargs_numerics['compute_mode'] = 'regular'
        if kwargs_numerics['compute_mode'] == 'adaptive' and 'supersampled_indexes' not in kwargs_numerics.keys():
            logger.info('Building adaptive grid')
            # pad is in pixels of the grid being built, so it has to track oversample --
            # otherwise a 5x grid would get a 5x narrower annulus in angular terms
            self.supersampled_indexes = self.build_adaptive_grid(pad=40 * oversample)
            kwargs_numerics['supersampled_indexes'] = self.supersampled_indexes
        # Only meaningful when the grid is at the detector pixel scale. At oversample > 1
        # supersampling_factor subdivides an already-fine subpixel, so the threshold of 5
        # does not apply.
        if oversample == 1 and kwargs_numerics['supersampling_factor'] < 5:
            warnings.warn('Supersampling factor less than 5 may not be sufficient for accurate results, especially when convolving with a non-trivial PSF')
        self.kwargs_numerics = kwargs_numerics            

        # set kwargs_psf
        if not kwargs_psf:
            kwargs_psf = SyntheticImage.DEFAULT_KWARGS_PSF
        self.psf_class = PSF(**kwargs_psf)

        # build point source class if needed
        ps_model_list = self.strong_lens.kwargs_model.get('point_source_model_list', [])
        if ps_model_list:
            point_source_class = backend_models.PointSource(
                point_source_type_list=ps_model_list,
                lens_model=self.strong_lens.lens_model,
                fixed_magnification_list=[False] * len(ps_model_list)
            )
        else:
            point_source_class = None

        # ray-shoot
        source_geometry = {}
        if selected_backend == 'chalcedon' and self.strong_lens.has_distinct_source_planes:
            source_geometry['source_redshift_list'] = self.strong_lens.source_redshift_list
        image_model = ImageModel(data_class=self.pixel_grid,
                                 psf_class=self.psf_class,
                                 lens_model_class=self.strong_lens.lens_model,
                                 source_model_class=self.strong_lens.source_light_model,
                                 lens_light_model_class=self.strong_lens.lens_light_model,
                                 point_source_class=point_source_class,
                                 kwargs_numerics=kwargs_numerics,
                                 **source_geometry)
        self.data = image_model.image(kwargs_lens=self.strong_lens.kwargs_lens,
                                       kwargs_source=self.strong_lens.kwargs_source,
                                       kwargs_lens_light=self.strong_lens.kwargs_lens_light,
                                       kwargs_ps=self.strong_lens.kwargs_ps,
                                       kwargs_extinction=self.strong_lens.kwargs_extinction,
                                       kwargs_special=self.strong_lens.kwargs_special,
                                       unconvolved=False,
                                       source_add=not self.deflector_only,
                                       lens_light_add=True,
                                       point_source_add=not self.deflector_only)

        if self.pieces:
            self.lens_surface_brightness = image_model.lens_surface_brightness(kwargs_lens_light=self.strong_lens.kwargs_lens_light, unconvolved=False)
            self.source_surface_brightness = image_model.source_surface_brightness(kwargs_source=self.strong_lens.kwargs_source, kwargs_lens=self.strong_lens.kwargs_lens, kwargs_extinction=self.strong_lens.kwargs_extinction, kwargs_special=self.strong_lens.kwargs_special, unconvolved=False)
        else:
            self.lens_surface_brightness, self.source_surface_brightness = None, None

        end = time.time()
        self.calc_time = end - start
        logger.info(f'Synthetic image calculation time: {util.calculate_execution_time(start, end, unit="s")}')

    @property
    def native_pixel_scale(self):
        """Detector pixel scale [arcsec/px], i.e. the scale of the exposures built from this.

        Equals ``pixel_scale`` unless the image was rendered with ``oversample > 1``.
        A property rather than a stored attribute so SyntheticImages pickled before
        ``oversample`` existed still answer it via the class-level default.
        """
        return self.pixel_scale * self.oversample

    @property
    def native_num_pix(self):
        """Side length in detector pixels of the image this bins down to."""
        return self.num_pix // self.oversample

    def __getstate__(self):
        state = self.__dict__.copy()
        # drop the PSF kernel on pickle: it's already cached on disk under psf_cache_dir
        # and is only consumed during __init__, so persisting it just duplicates ~2 MB per pickle
        state['psf_class'] = None
        return state

    def save_lightweight(self, path):
        """Write the lightweight ``.npz`` representation used by the romanisim path.

        Stores the image as ``float32`` plus a JSON metadata blob carrying only
        the scalars that downstream consumers (``_05_romanisim``,
        ``_06_h5_export``, ``calculate_snrs``) actually read. The full ``StrongLens`` and lenstronomy plumbing are not
        persisted; loaders should use :func:`mejiro.utils.util.load_synthetic_image`,
        which returns a :class:`LightweightSyntheticImage` for ``.npz`` paths.

        Parameters
        ----------
        path : str
            Destination path. Should end in ``.npz``.

        Notes
        -----
        Not compatible with the galsim path (``_05_galsim.py``); that
        step requires the full SyntheticImage and will raise if it sees
        lightweight outputs. ``self.pieces`` is ignored – per-piece arrays are
        not serialized.
        """
        sl = self.strong_lens
        band = self.band

        zp = _to_plain_float(self.magnitude_zeropoint)
        ip = self.instrument_params or {}
        det = ip.get('detector')
        if det is not None:
            # Roman detectors may flow through as int or as an 'SCA01'-style string; normalize.
            from mejiro.utils import roman_util
            try:
                det = roman_util.get_sca_int(det)
            except (TypeError, ValueError):
                det = int(det)
        det_pos = ip.get('detector_position')
        if det_pos is not None:
            det_pos = [int(det_pos[0]), int(det_pos[1])]

        meta = {
            'schema_version': LIGHTWEIGHT_SCHEMA_VERSION,
            'backend': self.backend,
            'band': band,
            'pixel_scale': float(self.pixel_scale),
            'fov_arcsec': float(self.fov_arcsec),
            'num_pix': int(self.num_pix),
            'oversample': int(self.oversample),
            'instrument_name': str(self.instrument_name),
            'instrument_params': {'detector': det, 'detector_position': det_pos},
            'magnitude_zeropoint': zp,
            'deflector_only': bool(self.deflector_only),
            'lens': {
                'name': str(sl.name),
                'z_lens': float(sl.z_lens),
                'z_source': float(sl.z_source),
                'has_realization': sl.realization is not None,
                'main_halo_mass': float(sl.get_main_halo_mass()),
                'einstein_radius': float(sl.get_einstein_radius()),
                'velocity_dispersion': float(sl.get_velocity_dispersion()),
                'magnification': float(sl.get_magnification()),
                'lens_magnitude': float(sl.get_lens_magnitude(band)),
                'source_magnitude': float(sl.get_source_magnitude(band)),
                'lensed_source_magnitude': float(sl.get_lensed_source_magnitude(band)),
            },
        }
        meta_bytes = json.dumps(meta).encode('utf-8')

        # Write atomically: np.savez auto-appends ".npz" when given a path string,
        # which makes atomic rename awkward, so pass an open file handle instead.
        tmp_path = path + '.tmp'
        with open(tmp_path, 'wb') as fh:
            np.savez(
                fh,
                data=np.ascontiguousarray(self.data, dtype=np.float32),
                meta=np.frombuffer(meta_bytes, dtype=np.uint8),
            )
        os.replace(tmp_path, path)

    def get_flux(self):
        """
        Calculate the total flux in counts/sec of the synthetic image by summing over all pixel values.

        Returns
        -------
        float
            The total flux of the synthetic image in counts/sec.
        """
        return np.sum(self.data)

    def get_maggies(self):
        """
        Calculate the total flux of the synthetic image in maggies. This is done by summing over all pixel values to get the total flux in counts/sec, and then converting that flux to maggies using the instrument's zero-point magnitude for the specified band.

        Returns
        -------
        float
            The total flux of the synthetic image in maggies.
        """
        from tdpy.exoplanet import relative_flux_from_delta_magnitude
        from tdpy.astro import magnitude_from_flux_at_zeropoint

        if self.magnitude_zeropoint is None:
            raise ValueError(
                "Cannot compute maggies: this image has no "
                "magnitude_zeropoint (lenstronomy amplitudes were provided "
                "at construction time)."
            )
        zeropoint = np.asarray(getattr(self.magnitude_zeropoint, 'value', self.magnitude_zeropoint)).item()  # [mag]
        magnitude = magnitude_from_flux_at_zeropoint(self.get_flux(), zeropoint)  # [mag]
        return float(relative_flux_from_delta_magnitude(magnitude))

    def build_adaptive_grid(self, pad):
        """
        Builds an adaptive grid mask based on the distance of image positions from the center of the scene. To ensure that the mask includes the image positions, the pad value should be at least two pixels but ideally much larger in order to capture the vast majority of the lensed source's flux.

        Parameters
        ----------
        pad : int
            Padding value to extend the minimum and maximum radii of the grid mask. Must be non-negative.

        Returns
        -------
        numpy.ndarray
            A boolean mask array where `True` indicates grid points within the adaptive grid range
            and `False` indicates points outside the range.

        Raises
        ------
        ValueError
            If the image positions cannot be calculated or are empty.

        Notes
        -----
        - The grid is centered around the scene, and the distances are calculated relative to the 
          lens center adjusted by the pixel scale.
        - The adaptive grid range is determined by the minimum and maximum radii of the image positions,
          adjusted by the padding value.
        - The range is clamped to ensure it does not exceed the bounds of the scene dimensions.
        """
        if pad < 0 or not isinstance(pad, (int)):
            raise ValueError(f"Padding value must be a non-negative integer.")

        image_positions = self.get_image_positions()
        if len(image_positions) == 0 or len(image_positions[0]) == 0 or len(image_positions[1]) == 0:
            raise ValueError(f"Failed to calculate image positions: {image_positions}")

        # calculate how far the images are from the center of the scene
        image_radii = []
        for x, y in zip(image_positions[0], image_positions[1]):
            image_radii.append(quadrature_pair(x - (self.num_pix // 2), y - (self.num_pix // 2)))

        x = np.linspace(-self.num_pix // 2, self.num_pix // 2, self.num_pix)
        y = np.linspace(-self.num_pix // 2, self.num_pix // 2, self.num_pix)
        X, Y = np.meshgrid(x, y)
        distance = quadrature_pair(X - (self.strong_lens.kwargs_lens[0]['center_x'] / self.pixel_scale),
                       Y - (self.strong_lens.kwargs_lens[0]['center_y'] / self.pixel_scale))

        min = np.min(image_radii) - pad
        if min < 0:
            min = 0
        max = np.max(image_radii) + pad
        if max > self.num_pix // 2:
            max = self.num_pix // 2

        return (distance >= min) & (distance <= max)

    def get_image_positions(self, ignore_substructure=True, pixel=True):
        """
        Calculate the image positions from the source position and lensing mass model. Wraps ``GalaxyGalaxy.get_image_positions()``, with the added functionality of returning the positions in pixel coordinates based on the pixel grid defined for this synthetic image.

        Parameters
        ----------
        ignore_substructure : bool, optional
            If True (default), ignores substructure in the lens model when computing image positions.
            If False, includes substructure in the calculation.
        pixel : bool, optional
            If True, the image positions are returned in pixel coordinates. 
            If False, the image positions are returned in lenstronomy's default angular coordinates. Default is True.

        Returns
        -------
        Tuple of arrays
            ([x coordinates], [y coordinates]) of the image positions. When ``pixel=True`` (default), coordinates are in pixels; when ``pixel=False``, coordinates are in lenstronomy's angular units (often arcseconds).
        """
        image_x, image_y = self.strong_lens.get_image_positions(ignore_substructure=ignore_substructure)

        if pixel:
            if self.coords is None:
                self._set_up_pixel_grid()
            return self.coords.map_coord2pix(ra=image_x, dec=image_y)
        else:
            return image_x, image_y
        
    def plot(self, savepath=None):
        """
        Quickly visualize the synthetic image.

        Parameters
        ----------
        savepath : str, optional
            The file path where the plot will be saved. If None, the plot 
            will not be saved. Default is None.

        Notes
        -----
        The image is displayed using a logarithmic scale (base 10).
        """
        import matplotlib.pyplot as plt

        plt.imshow(np.log10(self.data), origin='lower')
        plt.title(f'{self.strong_lens.name} (' + r'$z_{l}=$' + f'{self.strong_lens.z_lens:.2f}, ' + r'$z_{s}=$' + f'{self.strong_lens.z_source:.2f}' + f')\n{self.instrument_name} {self.band}')
        cbar = plt.colorbar()
        cbar.set_label(r'log$_{10}$(Counts/sec)')
        plt.xlabel('x [Pixels]')
        plt.ylabel('y [Pixels]')
        if savepath is not None:
            plt.savefig(savepath)
        plt.show()

    def overplot_subhalos(self, alpha=0.5,savepath=None):
        if self.strong_lens.realization is None:
            raise ValueError('No realization has been added to this StrongLens object.')

        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        for halo in self.strong_lens.realization.halos:
            if halo.mass < 1e7:
                plt.scatter(*self.coords.map_coord2pix(halo.x, halo.y), marker='.', color='#0C5DA5', alpha=alpha)
            elif halo.mass < 1e8:
                plt.scatter(*self.coords.map_coord2pix(halo.x, halo.y), marker='.', color='#00B945', alpha=alpha)
            else:
                plt.scatter(*self.coords.map_coord2pix(halo.x, halo.y), marker='.', color='#FF9500', alpha=alpha)

        plt.imshow(np.log10(self.data), origin='lower', cmap='binary')
        plt.title(f'{self.strong_lens.name}: {self.instrument_name} {self.band} band {self.data.shape}')
        cbar = plt.colorbar()
        cbar.set_label(r'log$_{10}$(Counts)')
        plt.xlabel('x [Pixels]')
        plt.ylabel('y [Pixels]')

        custom_legend_labels = [r'$> 10^8 \,M_\odot$', r'$10^7 - 10^8 \,M_\odot$', r'$< 10^7 \,M_\odot$']
        custom_colors = ['#FF9500', '#00B945', '#0C5DA5']
        custom_markers = ['.'] * 3
        custom_lines = [Line2D([0], [0], color=custom_colors[i], marker=custom_markers[i], lw=4, linestyle='None') for i in range(len(custom_colors))]
        plt.legend(custom_lines, custom_legend_labels)

        if savepath is not None:
            plt.savefig(savepath)
        plt.show()


def _to_plain_float(value):
    """Coerce a magnitude_zeropoint to a JSON-safe float, or None.

    Roman's ``get_zeropoint_magnitude`` returns a one-row astropy ``Column`` /
    ``Quantity`` slice; other instruments return plain scalars. Both paths need
    to round-trip through JSON.
    """
    if value is None:
        return None
    if hasattr(value, 'value'):  # astropy Quantity
        value = value.value
    if hasattr(value, '__len__'):
        if len(value) == 0:
            return None
        value = value[0]
    return float(value)


class LightweightStrongLens:
    """Minimal ``StrongLens`` stand-in loaded from a lightweight ``.npz``.

    Exposes only the attributes and accessor methods the romanisim-path
    pipeline reads from ``synthetic_image.strong_lens`` – redshifts,
    substructure flag, and the scalar ``get_*`` accessors. Each lightweight
    file is per-band, so the per-band magnitude accessors assert the
    requested band matches the stored band.
    """

    def __init__(self, meta):
        self._band = meta['band']
        lens_meta = meta['lens']
        self.name = lens_meta['name']
        self.z_lens = lens_meta['z_lens']
        self.z_source = lens_meta['z_source']
        # downstream only checks ``lens.realization is None`` to set the
        # substructure flag; a sentinel string preserves that semantics
        # without dragging a pyhalo realization onto disk.
        self.realization = '<lightweight>' if lens_meta['has_realization'] else None
        self._main_halo_mass = lens_meta['main_halo_mass']
        self._einstein_radius = lens_meta['einstein_radius']
        self._velocity_dispersion = lens_meta['velocity_dispersion']
        self._magnification = lens_meta['magnification']
        self._lens_magnitude = lens_meta['lens_magnitude']
        self._source_magnitude = lens_meta['source_magnitude']
        self._lensed_source_magnitude = lens_meta['lensed_source_magnitude']

    def _check_band(self, band):
        if band != self._band:
            raise ValueError(
                f"LightweightStrongLens stores only band {self._band!r}; "
                f"cannot return magnitude for band {band!r}. Load the "
                f"per-band lightweight file you actually want."
            )

    def get_main_halo_mass(self):
        return self._main_halo_mass

    def get_einstein_radius(self):
        return self._einstein_radius

    def get_velocity_dispersion(self):
        return self._velocity_dispersion

    def get_magnification(self):
        return self._magnification

    def get_lens_magnitude(self, band):
        self._check_band(band)
        return self._lens_magnitude

    def get_source_magnitude(self, band):
        self._check_band(band)
        return self._source_magnitude

    def get_lensed_source_magnitude(self, band):
        self._check_band(band)
        return self._lensed_source_magnitude


class LightweightSyntheticImage:
    """In-memory shim returned when loading a lightweight ``.npz``.

    Quacks like ``SyntheticImage`` for the attributes and methods consumed by
    the romanisim path. Not suitable for the galsim path (no lens model, PSF,
    or pixel-grid plumbing).
    """

    oversample = 1

    native_pixel_scale = SyntheticImage.native_pixel_scale
    native_num_pix = SyntheticImage.native_num_pix

    def __init__(self, data, meta):
        self.data = data
        self.band = meta['band']
        self.pixel_scale = meta['pixel_scale']
        self.fov_arcsec = meta['fov_arcsec']
        self.num_pix = meta['num_pix']
        # absent in schema_version 1, which predates oversampled rendering
        self.oversample = meta.get('oversample', 1)
        self.backend = meta.get('backend', 'unknown')
        self.instrument_name = meta['instrument_name']
        ip = dict(meta.get('instrument_params') or {})
        det_pos = ip.get('detector_position')
        if det_pos is not None:
            # round-trip as a tuple to match the original SyntheticImage shape
            ip['detector_position'] = tuple(det_pos)
        self.instrument_params = ip
        self.magnitude_zeropoint = meta['magnitude_zeropoint']
        self.deflector_only = meta.get('deflector_only', False)
        self.strong_lens = LightweightStrongLens(meta)
        self._meta = meta  # retained for debugging / introspection

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            data = np.asarray(f['data'])
            meta_bytes = f['meta'].tobytes()
        meta = json.loads(meta_bytes.decode('utf-8'))
        schema_version = meta.get('schema_version')
        if schema_version not in SUPPORTED_LIGHTWEIGHT_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported lightweight schema_version={schema_version!r} "
                f"(supported: {SUPPORTED_LIGHTWEIGHT_SCHEMA_VERSIONS}) in {path}"
            )
        return cls(data=data, meta=meta)

    def get_flux(self):
        """Total flux in counts/sec (sum over all pixels)."""
        return float(np.sum(self.data))

    get_maggies = SyntheticImage.get_maggies
    plot = SyntheticImage.plot
