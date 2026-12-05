import numpy as np
import pytest

from mejiro.analysis import stats


def test_chi_square():
    a = np.array([1, 2, 3])
    b = np.array([1, 2, 3])
    assert stats.chi_square(a, b) == 0

    a = np.array([[1, 2], [3, 4]])
    b = np.array([[1, 2], [3, 4]])
    assert stats.chi_square(a, b) == 0

    a = np.array([[1, 2], [3, 4]])
    b = np.array([[2, 2], [3, 4]])
    assert stats.chi_square(a, b) == 0.5

    a = np.array([1, 2, 3])
    b = np.array([2, 3])
    with pytest.raises(AssertionError):
        stats.chi_square(a, b)

    a = np.array([1, 2, 3])
    b = np.array([0, 2, 3])
    with pytest.raises(AssertionError):
        stats.chi_square(a, b)


def test_normalize():
    array = np.array([1, 2, 3])
    normalized_array = stats.normalize(array)
    assert np.isclose(np.sum(normalized_array), 1)
    assert np.allclose(normalized_array, np.array([0.16666667, 0.33333333, 0.5]))

    array = np.array([0, 0, 0])
    with pytest.raises(AssertionError):
        stats.normalize(array)


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
@pytest.mark.parametrize('container', ['array', 'masked', 'quantity'])
def test_normalize_reuses_shared_sum_and_keeps_zero_policy(dtype, container, monkeypatch):
    from unittest.mock import Mock
    from astropy import units as u
    from tdpy.statistics import normalize_by_sum

    values = np.array([[1., 2.], [3., 4.]], dtype=dtype)
    if container == 'masked':
        values = np.ma.array(values, mask=[[False, True], [False, False]])
    elif container == 'quantity':
        values = values * u.Jy
    original = values.copy()
    expected = values / np.sum(values)
    shared = Mock(wraps=normalize_by_sum)
    monkeypatch.setattr(stats, 'normalize_by_sum', shared)
    actual = stats.normalize(values)

    np.testing.assert_equal(actual, expected)
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
    assert type(actual) is type(expected) and actual.dtype == expected.dtype
    shared.assert_called_once_with(values, require_nonzero=True)
    np.testing.assert_equal(values, original)
    with pytest.raises(AssertionError, match='Sum of elements is zero'):
        stats.normalize(np.zeros(2, dtype=dtype))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_pandeia_count_sampling_reuses_sum_with_seeded_parity(dtype):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.statistics import normalize_by_sum

    source = Path(__file__).parents[2] / 'mejiro' / 'engines' / 'pandeia_engine.py'
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'PandeiaEngine')
    function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_get_cps_array')
    function.decorator_list = []
    namespace = {'np': np, 'normalize_by_sum': lambda values: values / np.sum(values)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    values = np.array([[1., 2.], [3., 4.]], dtype=dtype)
    original = values.copy()
    lens = SimpleNamespace(_set_classes=Mock())
    random_state = np.random.get_state()
    try:
        np.random.seed(42)
        expected = namespace['_get_cps_array'](lens, values, 100, 'F106', None)
        expected_next = np.random.random()
        shared = Mock(wraps=normalize_by_sum)
        namespace['normalize_by_sum'] = shared
        np.random.seed(42)
        actual = namespace['_get_cps_array'](lens, values, 100, 'F106', None)
        actual_next = np.random.random()
    finally:
        np.random.set_state(random_state)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype and actual_next == expected_next
    lens._set_classes.assert_not_called()
    shared.assert_called_once_with(values)
    np.testing.assert_array_equal(values, original)


def test_pandeia_zero_sum_keeps_sampling_failure_order():
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.statistics import normalize_by_sum

    source = Path(__file__).parents[2] / 'mejiro' / 'engines' / 'pandeia_engine.py'
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'PandeiaEngine')
    function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == '_get_cps_array')
    function.decorator_list = []
    namespace = {'np': np, 'normalize_by_sum': normalize_by_sum}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    lens = SimpleNamespace(_set_classes=Mock())
    with np.errstate(divide='ignore', invalid='ignore'):
        with pytest.raises(ValueError, match='NaN'):
            namespace['_get_cps_array'](lens, np.zeros((2, 2)), 10, 'F106', None)
    lens._set_classes.assert_not_called()


def test_pandeia_module_imports_shared_normalizer_with_engine_stubbed():
    import subprocess
    import sys

    code = '''
import sys, types, numpy as np
from unittest.mock import Mock
from tdpy.numerics import has_masked_or_complex_values
from tdpy.statistics import normalize_by_sum
pandeia = types.ModuleType("pandeia"); pandeia.__path__ = []
engine = types.ModuleType("pandeia.engine"); engine.__path__ = []
calc = types.ModuleType("pandeia.engine.calc_utils")
calc.build_default_calc = Mock(); calc.build_default_source = Mock()
perform = types.ModuleType("pandeia.engine.perform_calculation")
perform.perform_calculation = Mock()
sys.modules.update({"pandeia": pandeia, "pandeia.engine": engine,
                    "pandeia.engine.calc_utils": calc,
                    "pandeia.engine.perform_calculation": perform})
import mejiro.engines.pandeia_engine as module
assert module.normalize_by_sum is normalize_by_sum
assert module.has_masked_or_complex_values is has_masked_or_complex_values
predicate = Mock(wraps=has_masked_or_complex_values)
module.has_masked_or_complex_values = predicate
shared = Mock(wraps=normalize_by_sum)
module.normalize_by_sum = shared
values = np.array([[1., 2.], [3., 4.]])
lens = types.SimpleNamespace()
np.random.seed(42)
result = module.PandeiaEngine._get_cps_array(lens, values, 100, "F106", None)
assert result.shape == (2, 2) and np.isclose(result.sum(), 10.)
shared.assert_called_once_with(values)
counts = np.array([[0., 1., 100.], [10., 0., 0.1]])
original = counts.copy()
magnitudes = module.PandeiaEngine._convert_cps_to_magnitude(counts, "f106", 26.)
assert predicate.call_args.args[0] is counts
expected = np.array([[np.inf, 26., 21.], [23.5, np.inf, 28.5]])
np.testing.assert_allclose(magnitudes, expected)
np.testing.assert_array_equal(counts, original)
instrument = types.SimpleNamespace(get_zeropoint_magnitude=Mock(return_value=np.array([26.3])))
module.Roman = Mock(return_value=instrument)
default = module.PandeiaEngine._convert_cps_to_magnitude(counts, "f106", None, detector=7)
np.testing.assert_allclose(default, expected + 0.3)
instrument.get_zeropoint_magnitude.assert_called_once_with("F106", detector=7)
from astropy.units import Quantity
instrument.get_filter_center = Mock(return_value=Quantity(1.06, "um"))
assert module.PandeiaEngine._get_norm_wave("f106") == 1.06
instrument.get_filter_center.assert_called_once_with("F106")
def point_source():
    return {"spectrum": {"normalization": {}}, "position": {}}
module.build_default_source = Mock(side_effect=lambda **kwargs: point_source())
pixel_grid = types.SimpleNamespace(map_pix2coord=Mock(side_effect=lambda x, y: (x + 0.5, y + 0.5)))
sampled_scene, point_count = module.PandeiaEngine._phonion_sample(
    {"scene": [point_source()]}, np.array([[np.inf, np.inf, 24.], [np.inf, np.inf, np.inf]]),
    types.SimpleNamespace(pixel_grid=pixel_grid), 1.06, False)
assert point_count == 1
pixel_grid.map_pix2coord.assert_called_once_with(x=2, y=0)
assert sampled_scene["scene"][0]["position"] == {"x_offset": 0.5, "y_offset": -2.5}
assert sampled_scene["scene"][0]["spectrum"]["normalization"]["norm_flux"] == 24.
for invalid in (np.array([[-1.]]), np.array([[np.nan]]), np.array([[1. + 0j]]),
                np.ma.array([[1.]], mask=[[True]])):
    try:
        module.PandeiaEngine._convert_cps_to_magnitude(invalid, "F106", 26.)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid count rates accepted")
    assert predicate.call_args.args[0] is invalid
calc.build_default_calc.return_value = {"configuration": {"instrument": {}, "detector": {}}}
scene = types.SimpleNamespace(band="F106", data=counts, strong_lens=lens, oversample=1,
                              arcsec=2., magnitude_zeropoint=26.3, instrument_params={"detector": 7})
module.PandeiaEngine._get_cps_array = Mock(return_value=counts)
real_conversion = module.PandeiaEngine._convert_cps_to_magnitude
conversion = Mock(side_effect=RuntimeError("conversion reached"))
module.PandeiaEngine._convert_cps_to_magnitude = conversion
try:
    module.PandeiaEngine.get_roman_exposure(scene, 100.)
except RuntimeError as error:
    assert str(error) == "conversion reached"
else:
    raise AssertionError("expected conversion handoff")
conversion.assert_called_once_with(counts, "F106", 26.3, detector=7)
module.PandeiaEngine._convert_cps_to_magnitude = real_conversion
scene.pixel_grid = pixel_grid
calc.build_default_calc.return_value = {"configuration": {"instrument": {}, "detector": {}},
                                       "scene": [point_source()]}
detector = np.array([[7., 8.]])
perform.perform_calculation.return_value = {"2d": {"detector": detector}}
result = module.PandeiaEngine.get_roman_exposure(scene, 100.)
assert result[0] is detector
generated = perform.perform_calculation.call_args.args[0]["scene"]
assert len(generated) == 5
assert [item["spectrum"]["normalization"]["norm_wave"] for item in generated[:4]] == [1.06] * 4
assert [item["position"] for item in generated[:4]] == [
    {"x_offset": 0.5, "y_offset": -1.5}, {"x_offset": 0.5, "y_offset": -2.5},
    {"x_offset": 1.5, "y_offset": -0.5}, {"x_offset": 1.5, "y_offset": -2.5}]
calc.build_default_calc.return_value = {"configuration": {"instrument": {}, "detector": {}},
                                       "scene": [point_source()]}
module.PandeiaEngine._get_cps_array = Mock(side_effect=AssertionError("grid must not sample"))
grid_params = module.PandeiaEngine.defaults("Roman")
grid_params["num_samples"] = 0
result = module.PandeiaEngine.get_roman_exposure(scene, 100., engine_params=grid_params)
assert result[0] is detector
generated = perform.perform_calculation.call_args.args[0]["scene"]
assert len(generated) == 4
assert [item["spectrum"]["normalization"]["norm_flux"] for item in generated] == [26.3, 21.3, 23.8, 28.8]
assert [item["position"] for item in generated] == [
    {"x_offset": 0.5, "y_offset": -1.5}, {"x_offset": 0.5, "y_offset": -2.5},
    {"x_offset": 1.5, "y_offset": -0.5}, {"x_offset": 1.5, "y_offset": -2.5}]
scene.data = np.zeros((2, 3))
try:
    module.PandeiaEngine.get_roman_exposure(scene, 100., engine_params=grid_params)
except ValueError as error:
    assert "positive-count pixel" in str(error)
else:
    raise AssertionError("empty grid accepted")
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
