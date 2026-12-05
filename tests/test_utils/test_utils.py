import numpy as np
import pytest

from mejiro.utils import util


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('explicit_mask', [False, True])
def test_supersampling_comparison_reuses_peak_normalized_error(dtype, explicit_mask, monkeypatch):
    from pathlib import Path
    import runpy
    from unittest.mock import Mock
    from tdpy.statistics import maximum_absolute_over_peak

    source = Path(__file__).parents[2] / 'projects' / 'roman_data_challenge' / 'supersampling_convergence.py'
    print(f'Reading from {source}...')
    example = runpy.run_path(str(source))
    compare = example['compare']
    reference = np.array([[1., 2.], [4., 8.]], dtype=dtype)
    candidate = np.array([[1.1, 1.8], [4.3, 7.5]], dtype=dtype)
    original_reference, original_candidate = reference.copy(), candidate.copy()
    mask = np.array([[True, False], [True, True]]) if explicit_mask else None
    used_mask = mask if explicit_mask else reference > example['FLOOR_FRACTION'] * reference.max()
    diff = candidate - reference
    expected = {
        'median_frac_err': float(np.median(np.abs(diff[used_mask]) / reference[used_mask])),
        'max_over_peak': float(np.abs(diff).max() / reference.max()),
        'peak_ratio': float(candidate.max() / reference.max()),
        'flux_ratio': float(candidate.sum() / reference.sum()),
    }
    shared = Mock(wraps=maximum_absolute_over_peak)
    monkeypatch.setitem(compare.__globals__, 'maximum_absolute_over_peak', shared)
    assert compare(candidate, reference, mask=mask) == expected
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], diff)
    assert shared.call_args.args[1] == reference.max()
    np.testing.assert_array_equal(reference, original_reference)
    np.testing.assert_array_equal(candidate, original_candidate)


@pytest.mark.parametrize('path_kind', ['string', 'path'])
def test_pickle_wrapper_reuses_shared_writer_and_retains_bytes(tmp_path, monkeypatch, capsys, path_kind):
    import pickle
    from unittest.mock import Mock
    from tdpy.serialization import write_pickle

    output = tmp_path / 'fixture.pkl'
    output.write_bytes(b'old')
    path = str(output) if path_kind == 'string' else output
    value = {'values': [1, 2, 3], 'bytes': b'\x00\xff'}
    monkeypatch.setenv('TDPY_VERBOSITY', '1')
    assert util.write_pickle is write_pickle
    shared = Mock(wraps=write_pickle)
    monkeypatch.setattr(util, 'write_pickle', shared)

    assert util.pickle(path=path, thing=value) is None

    shared.assert_called_once_with(path, value)
    assert capsys.readouterr().out == f'Writing to {path}...\n'
    assert output.read_bytes() == pickle.dumps(value)
    assert util.unpickle(path) == value


@pytest.mark.parametrize('center', [None, (1.2, 3.4)])
def test_central_circle_uses_shared_aperture_mask(center, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.grids import circular_aperture_mask

    assert util.circular_aperture_mask is circular_aperture_mask
    shared = Mock(wraps=circular_aperture_mask)
    monkeypatch.setattr(util, 'circular_aperture_mask', shared)
    image = np.arange(35.).reshape(5, 7)
    original = image.copy()
    result = util.mask_central_circle(image, 0.4, SimpleNamespace(value=0.2), center=center, fill_value=-1.)
    center_y, center_x = (2, 3) if center is None else center
    row, column = np.ogrid[:5, :7]
    expected_mask = (column - center_x) ** 2 + (row - center_y) ** 2 <= (0.4 / 0.2) ** 2
    np.testing.assert_array_equal(result, np.where(expected_mask, -1., image))
    np.testing.assert_array_equal(image, original)
    shared.assert_called_once_with(image.shape, (center_x, center_y), 0.4 / 0.2)


@pytest.mark.parametrize('values', [
    np.array([-3.0, 1.0], dtype=np.float32),
    np.array([3, -1], dtype=np.int64),
    np.array([np.nan, 2.0]),
    np.array([-np.inf, 2.0]),
    np.array([-0.0, 0.0]),
])
def test_absolute_extremum_preserves_original_calculation(values):
    expected = np.max([abs(np.min(values)), abs(np.max(values))])
    actual = util.absolute_extremum(values)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)


def test_absolute_extremum_preserves_empty_input_error():
    with pytest.raises(ValueError):
        util.absolute_extremum(np.array([]))


def test_diagnostic_plots_share_absolute_extremum(monkeypatch):
    import ast
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from pathlib import Path
    from unittest.mock import Mock

    script = Path(__file__).resolve().parents[2] / 'mejiro/plots/diagnostic_plot.py'
    print(f'Reading from {script}...')
    tree = ast.parse(script.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {'get_v', 'residual'}]
    namespace = {'util': util, 'np': np, 'plt': plt, 'colors': colors}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(script), 'exec'), namespace)

    shared = Mock(wraps=util.absolute_extremum)
    monkeypatch.setattr(util, 'absolute_extremum', shared)
    monkeypatch.setattr(plt, 'show', lambda: None)
    first = np.array([[-5.0, 1.0], [2.0, 3.0]])
    second = np.array([[0.0, 9.0], [1.0, -2.0]])

    assert namespace['get_v']([first, second]) == 9.0
    namespace['residual'](first, second, normalization=2)
    image = plt.gcf().axes[0].images[0]
    expected_limit = np.max([abs(np.min((first - second) / 2)), abs(np.max((first - second) / 2))])
    assert (image.norm.vmin, image.norm.vmax) == (-expected_limit, expected_limit)
    assert shared.call_count == 3
    plt.close(plt.gcf())


def test_hwo_plot_limit_wrapper_delegates_to_shared_helper(monkeypatch):
    import ast
    from pathlib import Path
    from unittest.mock import Mock

    script = Path(__file__).resolve().parents[2] / 'projects/hwo/pipeline/hwo_subhalo_detection_compare.py'
    print(f'Reading from {script}...')
    tree = ast.parse(script.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'get_limit')
    namespace = {'util': util}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), 'exec'), namespace)
    shared = Mock(wraps=util.absolute_extremum)
    monkeypatch.setattr(util, 'absolute_extremum', shared)
    values = np.array([-4.0, 1.0])

    assert namespace['get_limit'](values) == 4.0
    shared.assert_called_once_with(values)


@pytest.mark.parametrize('typeplotback', ['white', 'dark', 'black', 'norm'])
def test_aas_style_renders_requested_theme(typeplotback, tmp_path):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba
    from mejiro.style import set_aas_style
    from PIL import Image
    from tdpy.plotting import plot_background_colors, plot_style, save_figure

    with plot_style('white'):
        set_aas_style(typeplotback)
        figure, axis = plt.subplots()
        line, = axis.plot([0, 1], [1, 0], color='red', label='data')
        legend = axis.legend()
        FigureCanvasAgg(figure).draw()
        background, foreground = plot_background_colors(typeplotback)
        assert figure.get_facecolor() == to_rgba(background)
        assert axis.get_facecolor() == to_rgba(background)
        assert all(to_rgba(tick.get_color()) == to_rgba(foreground) for tick in axis.get_xticklabels())
        assert to_rgba(legend.get_texts()[0].get_color()) == to_rgba(foreground)
        assert plt.rcParams['font.size'] == 10
        assert line.get_color() == 'red'
        path = save_figure(figure, tmp_path / 'theme')
        with Image.open(path) as image:
            assert image.convert('RGB').getpixel((0, 0)) == tuple(int(channel * 255) for channel in to_rgba(background)[:3])
        plt.close(figure)


@pytest.mark.parametrize("fwhm", [2.0, 6.0, 10.0])
def test_gaussian_kernel_preserves_original_width_and_boundary_mode(fwhm):
    from scipy.ndimage import gaussian_filter

    impulse = np.zeros((31, 31))
    impulse[15, 15] = 1.0
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))  # [pixel]
    expected = gaussian_filter(impulse, sigma=sigma)
    np.testing.assert_allclose(util.get_gaussian_kernel(fwhm, size=31), expected, rtol=1e-14)


def test_smallest_non_negative_element():
    # Test with an array containing both negative and non-negative elements
    array = np.array([-1, 0, 2, -3, 5])
    assert util.smallest_non_negative_element(array) == 0

    # Test with an array containing only non-negative elements
    array = np.array([3, 1, 4, 2])
    assert util.smallest_non_negative_element(array) == 1

    # Test with an array containing only negative elements
    array = np.array([-1, -2, -3])
    assert util.smallest_non_negative_element(array) is None

    # Test with an empty array
    array = np.array([])
    assert util.smallest_non_negative_element(array) is None

    # Test with an array containing a single non-negative element
    array = np.array([5])
    assert util.smallest_non_negative_element(array) == 5

    # Test with an array containing a single negative element
    array = np.array([-5])
    assert util.smallest_non_negative_element(array) is None

    # Test with an array containing zero
    array = np.array([0, 1, 2])
    assert util.smallest_non_negative_element(array) == 0

    # Test with an array containing large numbers
    array = np.array([1e10, 1e5, 1e2])
    assert util.smallest_non_negative_element(array) == 100.0


def test_replace_negatives():
    # Test with an array containing negative values
    arr = np.array([-1, 2, -3, 4])
    with pytest.warns(UserWarning,
                      match='Negative values in array have been replaced with 0'):
        result = util.replace_negatives(arr)
    expected = np.array([0, 2, 0, 4])
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"

    # Test with an array containing no negative values
    arr = np.array([1, 2, 3, 4])
    result = util.replace_negatives(arr)
    expected = np.array([1, 2, 3, 4])
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"

    # Test with an array containing all negative values
    arr = np.array([-1, -2, -3, -4])
    with pytest.warns(UserWarning,
                      match='Negative values in array have been replaced with 0'):
        result = util.replace_negatives(arr)
    expected = np.array([0, 0, 0, 0])
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"

    # Test with an empty array
    arr = np.array([])
    result = util.replace_negatives(arr)
    expected = np.array([])
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"

    # Test with a custom replacement value
    arr = np.array([-1, 2, -3, 4])
    with pytest.warns(UserWarning,
                      match='Negative values in array have been replaced with 99'):
        result = util.replace_negatives(arr, replacement=99)
    expected = np.array([99, 2, 99, 4])
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"

    # Test with a 2D array
    arr = np.array([[-1, 2], [-3, 4]])
    with pytest.warns(UserWarning,
                      match='Negative values in array have been replaced with 0'):
        result = util.replace_negatives(arr)
    expected = np.array([[0, 2], [0, 4]])
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"


@pytest.mark.parametrize(
    "legacy_helper",
    [util.smooth_negative_pixels, util.smooth_nan_pixels, util.smooth_pixels],
)
def test_legacy_smoothing_helpers_preserve_valid_pixels(legacy_helper):
    image = np.array([[0.0, 1.0], [2.0, 3.0]])
    original = image.copy()

    result = legacy_helper(image)

    assert result is image
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize(
    "legacy_helper",
    [util.smooth_negative_pixels, util.smooth_nan_pixels, util.smooth_pixels],
)
@pytest.mark.parametrize("bad_value", [-1.0, np.nan, np.inf])
def test_legacy_smoothing_helpers_reject_invalid_pixels_without_modifying(
    legacy_helper, bad_value
):
    image = np.array([[0.0, bad_value], [2.0, 3.0]])
    original = image.copy()

    with pytest.raises(ValueError, match="no pixels were replaced"):
        legacy_helper(image)

    np.testing.assert_array_equal(image, original)


def test_validate_rendered_image_preserves_valid_pixels():
    image = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    original = image.copy()

    result = util.validate_rendered_image(image, label="test scene")

    assert result is image
    np.testing.assert_array_equal(image, original)


def test_validate_rendered_image_preserves_input_dtype():
    image = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)

    result = util.validate_rendered_image(image)

    assert result is image
    assert result.dtype == image.dtype


@pytest.mark.parametrize("helper", [util.validate_rendered_image, util.smooth_negative_pixels,
                                    util.smooth_nan_pixels, util.smooth_pixels])
def test_rendered_image_helpers_reject_masked_pixels_without_modifying_input(helper):
    image = np.ma.array([[0.0, 7.0], [2.0, 3.0]], mask=[[False, True], [False, False]])
    original = image.copy()

    with pytest.raises(ValueError, match="masked pixels; no pixels were replaced"):
        helper(image)

    np.testing.assert_array_equal(image.data, original.data)
    np.testing.assert_array_equal(image.mask, original.mask)


def test_validate_rendered_image_accepts_fully_unmasked_container():
    image = np.ma.array([[0.0, 1.0], [2.0, 3.0]], mask=False, dtype=np.float32)
    original = image.copy()

    result = util.validate_rendered_image(image)

    np.testing.assert_array_equal(result, original.data)
    np.testing.assert_array_equal(image.mask, original.mask)
    assert result.dtype == image.dtype


@pytest.mark.parametrize("bad_value", [-1.0, np.nan, np.inf])
def test_validate_rendered_image_rejects_invalid_pixels(bad_value):
    image = np.array([[0.0, bad_value], [2.0, 3.0]])

    with pytest.raises(ValueError, match="no pixels were replaced"):
        util.validate_rendered_image(image, label="test scene")


def test_create_centered_box():
    # check even N
    with pytest.raises(ValueError):
        util.create_centered_box(4, 4)

    # check even box size
    with pytest.raises(ValueError):
        util.create_centered_box(5, 4)

    # check box size \leq N
    with pytest.raises(ValueError):
        util.create_centered_box(5, 6)

    # check single True
    result = util.create_centered_box(1, 1)
    expected = np.ones((1, 1), dtype=bool)
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"

    # check all Trues
    result = util.create_centered_box(5, 5)
    expected = np.ones((5, 5), dtype=bool)
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"

    # check a standard case
    result = util.create_centered_box(5, 3)
    expected = np.array([[False, False, False, False, False],
                         [False, True, True, True, False],
                         [False, True, True, True, False],
                         [False, True, True, True, False],
                         [False, False, False, False, False]])
    assert np.array_equal(result, expected), f"Expected {expected}, but got {result}"


@pytest.mark.parametrize('script_name', ['hwo_subhalo_detection_compare.py', 'subhalo_detection_compare.py'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_hwo_pipeline_distances_reuse_pairwise_quadrature(script_name, dtype):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    from tdpy.numerics import quadrature_pair

    source = Path(__file__).resolve().parents[2] / 'projects/hwo/pipeline' / script_name
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == 'tdpy.numerics' and any(alias.name == 'quadrature_pair' for alias in node.names)]
    assert len(imports) == 1
    imported = {}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(source), 'exec'), imported)
    assert imported['quadrature_pair'] is quadrature_pair
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'process_lens')
    assignments = [node for node in ast.walk(function) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id in {'image_distance', 'mask'}
                           for target in node.targets)
                   and any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                           and call.func.id == 'quadrature_pair' for call in ast.walk(node.value))]
    assert len(assignments) == (1 if script_name.startswith('hwo_') else 2)
    image_x = np.array([0., 1., -2.], dtype=dtype)
    image_y = np.array([0., -1., 3.], dtype=dtype)
    yy, xx = np.indices((4, 5))
    shared = Mock(wraps=quadrature_pair)
    namespace = {'quadrature_pair': shared, 'image_x': image_x, 'image_y': image_y,
                 'xx': xx, 'yy': yy, 'coords_x': 2., 'coords_y': 1., 'radius_pix': np.sqrt(2.)}
    for assignment in assignments:
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    np.testing.assert_array_equal(namespace['image_distance'], np.sqrt(image_x**2 + image_y**2))
    if script_name == 'subhalo_detection_compare.py':
        np.testing.assert_array_equal(namespace['mask'], np.sqrt((xx - 2.)**2 + (yy - 1.)**2) > np.sqrt(2.))
    assert shared.call_count == len(assignments)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('pad', [0, 1, 100])
def test_adaptive_grid_reuses_quadrature_without_changing_mask(dtype, pad, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import mejiro.synthetic_image as module
    from tdpy.numerics import quadrature_pair

    positions = (np.array([3., 5.], dtype=dtype), np.array([3., 4.], dtype=dtype))
    original = tuple(values.copy() for values in positions)
    image = module.SyntheticImage.__new__(module.SyntheticImage)
    image.num_pix = 7
    image.pixel_scale = 0.1
    image.strong_lens = SimpleNamespace(kwargs_lens=[{'center_x': 0.03, 'center_y': -0.04}])
    image.get_image_positions = lambda: positions
    radii = [np.sqrt((image_x - image.num_pix // 2)**2 + (image_y - image.num_pix // 2)**2)
             for image_x, image_y in zip(*positions)]
    coordinates = np.linspace(-image.num_pix // 2, image.num_pix // 2, image.num_pix)
    grid_x, grid_y = np.meshgrid(coordinates, coordinates)
    distance = np.sqrt((grid_x - 0.03 / image.pixel_scale)**2 + (grid_y + 0.04 / image.pixel_scale)**2)
    expected = ((distance >= max(0, np.min(radii) - pad))
                & (distance <= min(image.num_pix // 2, np.max(radii) + pad)))
    assert module.quadrature_pair is quadrature_pair
    shared = Mock(wraps=quadrature_pair)
    monkeypatch.setattr(module, 'quadrature_pair', shared)
    actual = image.build_adaptive_grid(pad)
    np.testing.assert_array_equal(actual, expected)
    assert shared.call_count == len(radii) + 1
    for values, snapshot in zip(positions, original):
        np.testing.assert_array_equal(values, snapshot)


@pytest.mark.parametrize(('shape', 'center', 'inner', 'outer'), [
    ((7, 9), (4, 3), 0., 3.),
    ((7, 9), (2.5, 1.25), 1., 4.),
    ((7, 7), (3, 3), np.nextafter(np.sqrt(2.), 0.), np.sqrt(2.)),
    ((4, 6), (-1, 8), 0., 5.),
    ((0, 3), (0, 0), 0., 1.),
    ((3, 4), (1, 1), 2., 1.),
])
def test_annular_mask_reuses_pairwise_quadrature(shape, center, inner, outer, monkeypatch):
    from unittest.mock import Mock
    from mejiro.analysis import regions
    from tdpy.numerics import quadrature_pair

    rows, columns = np.ogrid[:shape[0], :shape[1]]
    distance = np.sqrt((columns - center[0])**2 + (rows - center[1])**2)
    expected = (inner <= distance) & (distance <= outer)
    assert regions.quadrature_pair is quadrature_pair
    shared = Mock(wraps=quadrature_pair)
    monkeypatch.setattr(regions, 'quadrature_pair', shared)
    actual = regions.annular_mask(*shape, center, inner, outer)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], columns - center[0])
    np.testing.assert_array_equal(shared.call_args.args[1], rows - center[1])


@pytest.mark.parametrize(('size', 'radius'), [
    (7, .1), (7, 1.), (7, np.nextafter(np.sqrt(2.), 0.)),
    (7, np.sqrt(2.)), (7, 3.), (7, np.nan), (47, 10),
])
def test_create_centered_circle_reuses_annulus_with_original_boundaries(size, radius, monkeypatch):
    from unittest.mock import Mock
    from mejiro.analysis.regions import annular_mask

    center = size // 2
    expected = np.array([[np.sqrt((row - center)**2 + (column - center)**2) <= radius
                          for column in range(size)] for row in range(size)], dtype=bool)
    assert util.annular_mask is annular_mask
    shared = Mock(wraps=annular_mask)
    monkeypatch.setattr(util, 'annular_mask', shared)
    actual = util.create_centered_circle(size, radius)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.dtype(bool)
    shared.assert_called_once_with(size, size, (center, center), 0, radius)


@pytest.mark.parametrize(('size', 'radius', 'message'), [
    (4, 1., 'odd number'), (5, 0., 'positive'), (5, -1., 'positive'), (5, 3., 'less than or equal'),
])
def test_create_centered_circle_preserves_validation(size, radius, message):
    with pytest.raises(ValueError, match=message):
        util.create_centered_circle(size, radius)


def test_get_gaussian_kernel():
    # shape
    kernel = util.get_gaussian_kernel(fwhm=2.0, size=11)
    assert kernel.shape == (11, 11)

    # gaussian_filter on a unit impulse preserves total mass
    assert kernel.sum() == pytest.approx(1.0, abs=1e-12)

    # peak is at the center pixel
    center = (11 // 2, 11 // 2)
    assert np.unravel_index(np.argmax(kernel), kernel.shape) == center

    # 4-fold symmetry: horizontal, vertical, both diagonals
    np.testing.assert_allclose(kernel, kernel[::-1, :])
    np.testing.assert_allclose(kernel, kernel[:, ::-1])
    np.testing.assert_allclose(kernel, kernel.T)

    # FWHM check: at the half-width of fwhm/2 from center, value is half the peak.
    # use a large grid + integer fwhm so the half-width lands exactly on a pixel.
    big = util.get_gaussian_kernel(fwhm=10.0, size=51)
    c = 51 // 2
    assert big[c, c + 5] / big[c, c] == pytest.approx(0.5, rel=1e-6)
    assert big[c + 5, c] / big[c, c] == pytest.approx(0.5, rel=1e-6)

    # larger fwhm spreads the kernel: the off-center/center value ratio grows
    narrow = util.get_gaussian_kernel(fwhm=2.0, size=15)
    wide = util.get_gaussian_kernel(fwhm=6.0, size=15)
    c = 7
    off = (c, c + 3)
    center = (c, c)
    assert wide[off] / wide[center] > narrow[off] / narrow[center]


def test_build_meshgrid():
    # scene_size=4, pixel_scale=1: ceil(4/1)=4 -> bumped to 5 (must be odd)
    X, Y = util.build_meshgrid(scene_size=4.0, pixel_scale=1.0)

    assert X.shape == (5, 5)
    assert Y.shape == (5, 5)

    # endpoints are exactly +/- scene_size/2
    assert X[0, 0] == pytest.approx(-2.0)
    assert X[0, -1] == pytest.approx(2.0)
    assert Y[0, 0] == pytest.approx(-2.0)
    assert Y[-1, 0] == pytest.approx(2.0)

    # odd num_pix -> exact zero at the center
    assert X[2, 2] == 0.0
    assert Y[2, 2] == 0.0

    # default 'xy' indexing: X varies along axis 1, Y varies along axis 0
    np.testing.assert_allclose(X[0], np.linspace(-2.0, 2.0, 5))
    np.testing.assert_allclose(Y[:, 0], np.linspace(-2.0, 2.0, 5))
    # ...so X is constant down a column and Y is constant across a row
    np.testing.assert_allclose(X[:, 3], np.full(5, X[0, 3]))
    np.testing.assert_allclose(Y[3, :], np.full(5, Y[3, 0]))


@pytest.mark.parametrize("center, center_xy", [(None, (3, 2)), ((1, 2), (2, 1))])
def test_mask_central_circle_preserves_notebook_center_and_radius_conventions(center, center_xy):
    from astropy import units

    image = np.arange(35, dtype=float).reshape(5, 7)
    radius_arcsec = 0.5  # [arcsec]
    pixel_scale = 0.5 * units.arcsec / units.pixel  # [arcsec / pixel]
    expected_mask = np.zeros(image.shape, dtype=bool)
    cx, cy = center_xy
    expected_mask[cy, cx] = True
    expected_mask[cy - 1, cx] = True
    expected_mask[cy + 1, cx] = True
    expected_mask[cy, cx - 1] = True
    expected_mask[cy, cx + 1] = True

    result = util.mask_central_circle(image, radius_arcsec, pixel_scale, center=center)

    np.testing.assert_array_equal(np.isnan(result), expected_mask)
    np.testing.assert_array_equal(result[~expected_mask], image[~expected_mask])


def test_rotate_array():
    # use uint8 so PIL accepts the array on every platform/version
    arr = np.array([[10, 20, 30],
                    [40, 50, 60],
                    [70, 80, 90]], dtype=np.uint8)

    # shape is preserved (PIL.Image.rotate without expand=True keeps original size)
    rotated = util.rotate_array(arr, angle=45)
    assert rotated.shape == arr.shape

    # rotation by 0 is the identity
    np.testing.assert_array_equal(util.rotate_array(arr, 0), arr)

    # rotation by 360 is the identity
    np.testing.assert_array_equal(util.rotate_array(arr, 360), arr)

    # a non-identity rotation actually changes an asymmetric pattern
    asym = np.zeros((5, 5), dtype=np.uint8)
    asym[0, 0] = 255
    rotated_asym = util.rotate_array(asym, angle=90, fillcolor=0)
    assert not np.array_equal(rotated_asym, asym)
    # PIL rotates counter-clockwise by 90 degrees: (0, 0) -> (4, 0)
    assert rotated_asym[4, 0] == 255


def test_polar_to_cartesian():
    # at the origin, any angle gives (0, 0)
    x, y = util.polar_to_cartesian(0.0, 1.234)
    assert x == pytest.approx(0.0)
    assert y == pytest.approx(0.0)

    # cardinal directions on the unit circle
    cases = [
        (1.0, 0.0,           1.0,  0.0),
        (1.0, np.pi / 2,     0.0,  1.0),
        (1.0, np.pi,        -1.0,  0.0),
        (1.0, 3 * np.pi / 2, 0.0, -1.0),
    ]
    for r, theta, expected_x, expected_y in cases:
        x, y = util.polar_to_cartesian(r, theta)
        assert x == pytest.approx(expected_x, abs=1e-12)
        assert y == pytest.approx(expected_y, abs=1e-12)

    # diagonal: r=sqrt(2), theta=pi/4 -> (1, 1)
    x, y = util.polar_to_cartesian(np.sqrt(2), np.pi / 4)
    assert x == pytest.approx(1.0, abs=1e-12)
    assert y == pytest.approx(1.0, abs=1e-12)

    # negative r flips the point through the origin
    x, y = util.polar_to_cartesian(-1.0, 0.0)
    assert x == pytest.approx(-1.0)
    assert y == pytest.approx(0.0, abs=1e-12)

    # vectorises over numpy arrays
    r = np.array([1.0, 2.0])
    theta = np.array([0.0, np.pi / 2])
    x, y = util.polar_to_cartesian(r, theta)
    np.testing.assert_allclose(x, [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(y, [0.0, 2.0], atol=1e-12)


@pytest.mark.parametrize(("radius", "angle"), [
    (2.0, -np.pi / 3.0),
    ([1.0, 2.0], np.array([0.0, np.pi / 2.0])),
    (np.array([-2.0, 0.0, 3.0], dtype=np.float32), np.float32(0.25)),
    (np.array([[1.0], [-2.0]]), np.array([0.0, np.pi / 3.0, np.pi])),
    (np.empty((0, 1)), np.array([0.0, np.pi])),
])
def test_polar_to_cartesian_preserves_formula_and_broadcasting(radius, angle):
    expected = (radius * np.cos(angle), radius * np.sin(angle))

    actual = util.polar_to_cartesian(r=radius, theta=angle)

    for coordinate, reference in zip(actual, expected):
        np.testing.assert_array_equal(coordinate, reference)
        assert np.shape(coordinate) == np.shape(reference)


def test_polar_to_cartesian_delegates_to_tdpy(monkeypatch):
    import tdpy

    calls = []
    expected = (object(), object())

    def convert(radius, angle):
        calls.append((radius, angle))
        return expected

    monkeypatch.setattr(tdpy, 'retr_xposypos', convert)

    assert util.polar_to_cartesian(r=2.0, theta=0.25) is expected
    assert calls == [(2.0, 0.25)]


def test_percent_change():
    # docstring examples
    assert util.percent_change(50, 75) == pytest.approx(50.0)
    assert util.percent_change(100, 80) == pytest.approx(-20.0)

    # no change
    assert util.percent_change(42, 42) == pytest.approx(0.0)

    # the denominator is abs(old): going from -100 to -80 is a +20% change,
    # not a -20% change
    assert util.percent_change(-100, -80) == pytest.approx(20.0)

    # sign change
    assert util.percent_change(-100, 100) == pytest.approx(200.0)

    # 10x growth
    assert util.percent_change(1, 10) == pytest.approx(900.0)


def test_percent_difference():
    # 0% when the values are equal
    assert util.percent_difference(10, 10) == pytest.approx(0.0)
    assert util.percent_difference(7.5, 7.5) == pytest.approx(0.0)

    # standard percent-difference formula: |a-b| / mean(a,b) * 100
    # (10, 20) -> 10 / 15 * 100 = 200/3
    assert util.percent_difference(10, 20) == pytest.approx(200.0 / 3.0)
    # (10, 15) -> 5 / 12.5 * 100 = 40
    assert util.percent_difference(10, 15) == pytest.approx(40.0)
    # (1, 3) -> 2 / 2 * 100 = 100
    assert util.percent_difference(1, 3) == pytest.approx(100.0)

    # symmetric in its arguments
    assert util.percent_difference(7, 13) == pytest.approx(util.percent_difference(13, 7))


def test_center_crop_image():
    # cropping to the original shape returns the same object (identity)
    arr = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    same = util.center_crop_image(arr, (3, 3))
    assert same is arr

    # 5x5 -> 3x3 returns the centered 3x3 block
    arr = np.arange(25).reshape(5, 5)
    result = util.center_crop_image(arr, (3, 3))
    expected = np.array([[6, 7, 8],
                         [11, 12, 13],
                         [16, 17, 18]])
    np.testing.assert_array_equal(result, expected)

    # 7x7 -> 1x1 returns the single center pixel
    arr = np.arange(49).reshape(7, 7)
    result = util.center_crop_image(arr, (1, 1))
    np.testing.assert_array_equal(result, np.array([[24]]))

    # rectangular crop: 5x5 -> (3, 5) takes the center 3 rows, all columns
    arr = np.arange(25).reshape(5, 5)
    result = util.center_crop_image(arr, (3, 5))
    np.testing.assert_array_equal(result, arr[1:4, :])
    assert result.shape == (3, 5)


def test_center_crop_image_rejects_even_dimensions():
    odd = np.zeros((5, 5))
    even_src = np.zeros((4, 4))

    # even input array
    with pytest.raises(ValueError, match='Input array must have odd dimensions'):
        util.center_crop_image(even_src, (3, 3))

    # even target shape (one axis even is enough)
    with pytest.raises(ValueError, match='Requested shape must have odd dimensions'):
        util.center_crop_image(odd, (2, 3))
    with pytest.raises(ValueError, match='Requested shape must have odd dimensions'):
        util.center_crop_image(odd, (3, 2))

    # target larger than source
    with pytest.raises(ValueError, match='larger than input shape'):
        util.center_crop_image(odd, (7, 7))
