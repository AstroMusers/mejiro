import numpy as np

from mejiro.galaxy_galaxy import Sample1
from mejiro.instruments.roman import Roman
from mejiro.neighbors import Satellites, Scene, draw_neighbors
from mejiro.synthetic_image import SyntheticImage

strong_lens = Sample1()

# Draw the neighbors once, for every band that will be rendered
scene = Scene.from_strong_lens(strong_lens, fov_arcsec=10, bands=('F106', 'F129'))
satellites = Satellites(band='F129', mag_limit=28)
print(f'{satellites.expected_number(scene):.2f} satellites expected')

neighbors = draw_neighbors([satellites], scene, np.random.default_rng(42))
print(neighbors)

# Then add them to each image
synthetic_image = SyntheticImage(strong_lens=strong_lens,
                                 instrument=Roman(),
                                 band='F129',
                                 fov_arcsec=10,
                                 neighbors=neighbors)
