from dataclasses import dataclass

import numpy as np

from mejiro.galaxy_galaxy import Sample1
from mejiro.neighbors import Satellites, Scene, draw_neighbors


@dataclass
class ScaledSatellites(Satellites):
    """The usual satellites, but more or fewer of them."""
    factor: float = 2.

    def expected_number(self, scene):
        return self.factor * super().expected_number(scene)


scene = Scene.from_strong_lens(Sample1(), fov_arcsec=10, bands=('F129',))
model = ScaledSatellites(band='F129', mag_limit=28, factor=3.)
neighbors = draw_neighbors([model], scene, np.random.default_rng(42))
