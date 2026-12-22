Neighbors
=========

``mejiro.neighbors`` decides which other galaxies share a scene with a strong lens: how many there are, where, how bright, and what color. In the pipeline, ``synthetic_image.neighbors`` in the config turns them on (see :doc:`../usage/configuration`):

.. code-block:: yaml

    synthetic_image:
      neighbors:
        - model: satellites
          band: F129
          mag_limit: 28
        - model: field
          band: F129
          mag_bright: 21
          mag_limit: 28

In a 10 arcsec Roman tile, this adds about 0.7 satellites and eight field galaxies on average. ``_04_create_synthetic_images.py`` draws each system's neighbors once, so they're the same in every band, and lists them in ``neighbors_<name>.ecsv`` next to the images.

Neighbors have light but no mass, so the ones that should distort the arcs are left out (see below).

Satellites
----------

The number of satellites follows from the lens galaxy's halo mass and stellar mass, through the conditional stellar mass function of `van Uitert et al. 2016 <https://arxiv.org/abs/1601.06791>`__. About half of Roman lenses have none in their tile. A satellite's color is the lens galaxy's, slightly bluer the fainter it is, with some scatter.

With the halo masses that SLHammocks gives the pipeline's lenses, the model can be compared with the number of satellites around early-type galaxies in COSMOS, measured by `Nierenberg et al. 2012 <https://arxiv.org/abs/1202.2125>`__. This is for hosts with a stellar mass of 10\ :sup:`11` to 10\ :sup:`11.5` M\ :sub:`sun` at redshift 0.4 to 0.8, and satellites within 0.02 to 0.5 virial radii:

.. list-table::
   :header-rows: 1

   * - Magnitudes fainter than the host, up to
     - Model
     - Observed
   * - 1.5
     - 0.4
     - 0.5 ± 0.15
   * - 2.5
     - 0.9
     - 1.0 ± 0.2
   * - 3.5
     - 1.5
     - 1.7 ± 0.3
   * - 4.5
     - 2.1
     - 2.4 ± 0.5
   * - 5.5
     - 2.8
     - 5 ± 1.5

The model gives too few satellites more than about 5 magnitudes fainter than the host. The tilt and scatter in their colors are choices, not fits to data.

Field galaxies
--------------

These are drawn from the galaxy tables of ``_01a_generate_galaxy_tables.py``, the population that the lenses and sources come from too. The number per unit area, the colors and the redshifts are therefore SkyPy's. Two things to know:

- The tables become incomplete at a magnitude of about 28 in the near infrared, so a fainter ``mag_limit`` adds too few galaxies.
- About one 10 arcsec tile in ten has a field galaxy brighter than F129 = 21. Set ``mag_bright`` to leave those out.

By default, the lens galaxy deflects the light of the field galaxies behind it, so a well-aligned one can be multiply imaged. Set ``lens_background: false`` to turn that off.

Keeping the arcs clear
----------------------

A massive galaxy close to an arc would distort it. Since neighbors have no mass here, showing one there would be wrong, so any neighbor that should shear the nearest arc by more than ``synthetic_image.neighbors_max_shear`` (0.05 by default) is left out. This applies to satellites and field galaxies alike.

The shear is estimated from the neighbor's stellar mass, redshift and distance from the arcs: see :func:`mejiro.neighbors.shear_on_arcs`. A galaxy behind the source doesn't affect the arcs, so it always stays, however massive it is. For Roman lenses, the check removes about a third of the satellites, including three quarters of those above 10\ :sup:`10.5` M\ :sub:`sun`, and one in twenty field galaxies:

.. list-table::
   :header-rows: 1

   * - ``neighbors_max_shear``
     - Satellites per tile
     - Field galaxies per tile
   * - 0.05
     - 0.66
     - 7.9
   * - 0.1
     - 0.77
     - 8.1
   * - ``null`` (no check)
     - 0.98
     - 8.3

A neighbor just below the default limit would still have changed the arcs' images by 10 to 35% (the summed absolute difference, relative to the arcs' flux), so lower the limit if that matters to you. The estimate leaves out the scatter in the mass of galaxies at a given stellar mass, and it's an upper limit for star-forming ones.

Deflector-only systems get the same check, although they have no arcs. Otherwise, large neighbors would only be found close to lens galaxies without arcs. The ``shear`` column of ``neighbors_<name>.ecsv`` gives each remaining neighbor's estimate.

From Python
-----------

.. literalinclude:: ../examples/neighbors_satellites.py
    :language: python

Changing the method
-------------------

A model is a subclass of :class:`mejiro.neighbors.NeighborModel` with two methods: ``expected_number(scene)``, the mean number of neighbors in a scene, and ``sample(scene, number, rng)``, which draws that many. The arcs are kept clear of any model's neighbors. To change only one of the methods, subclass one of the models above:

.. literalinclude:: ../examples/neighbors_custom.py
    :language: python

To use your class in the pipeline, put it in a module that Python can import, and give its name in the config. The other items are its parameters:

.. code-block:: yaml

    synthetic_image:
      neighbors:
        - model: my_package.my_module:ScaledSatellites
          band: F129
          mag_limit: 28
          factor: 3

``neighbors``
*************

.. automodule:: mejiro.neighbors
    :members:
    :undoc-members:
    :show-inheritance:
