"""
Generates synthetic images: idealized images with no noise or detector effects
(optionally, convolved with PSF).

The YAML config's ``jaxtronomy.use_jax`` selects the execution path:

* ``use_jax: False`` -- lenstronomy ray-shooting in a fork-context
  ``ProcessPoolExecutor``.

* ``use_jax: True`` -- ray-shooting routed through jaxtronomy by flipping
  ``StrongLens.use_jax`` to True on every profile in ``_JAXXED_MODELS`` before
  constructing the SyntheticImage. Execution topology is selected from
  ``jaxtronomy.jax_platform``:

  * ``cpu`` -- ``ProcessPoolExecutor`` with a **spawn** multiprocessing context.
    Each worker imports JAX after ``JAX_PLATFORM_NAME`` is set, and all workers
    share an on-disk JAX compilation cache so the JIT cost for each unique
    ``lens_model_list`` signature is paid only once across the whole run.

  * ``gpu`` -- single-process sequential execution, bucketed by lens model
    signature so the JIT cache is reused within each bucket. One in-flight
    kernel per GPU; oversubscribing N processes onto one device thrashes memory.

Worker threading (JAX CPU path):
    Three layered controls keep N workers from collectively oversubscribing
    the host:

    1. BLAS/OMP env vars (``OMP_NUM_THREADS`` etc.) set below before numpy
       imports, so NumPy/SciPy/galsim stay single-threaded in every worker.
    2. ``XLA_FLAGS`` set in ``_jax_worker_init`` (unconditional assignment, not
       setdefault, so an inherited shell value cannot mask it):
       ``--xla_cpu_multi_thread_eigen=false`` disables Eigen op-level
       parallelism; ``--xla_force_host_platform_device_count=1`` keeps JAX
       to one logical CPU device per worker.
    3. ``os.sched_setaffinity`` in ``_jax_worker_init`` pins each worker to a
       single core (ids handed out via a ``multiprocessing.Queue`` built in
       ``_run_jax_cpu``). This is the actual hard cap: jaxlib sizes its CPU
       thread pools from the affinity mask, so pinning *before* ``import jax``
       keeps a worker to a handful of threads rather than one per core.
       Measured on jaxlib 0.9.0.1: 7 threads pinned vs 357 unpinned.

Input comes from step 02 or 03 (``--prev-step``, default 03); outputs land in
``<pipeline_dir>/04/`` for consumption by the 05 scripts.

``synthetic_image.neighbors`` in the config adds satellites of the lens galaxy and galaxies along
the line of sight (see ``mejiro.neighbors``). Each system's are drawn once, so they're the same in
every band, and listed in ``neighbors_<name>.ecsv`` next to its images.

Usage:
    python3 _04_create_synthetic_images.py --config <config.yaml> [--data_dir <dir>] [--prev-step {02,03}] [--resume] [--sequential]
"""
import os

# Single-thread BLAS/OMP in every worker; must happen before numpy imports.
# JAX/XLA threading and per-worker CPU affinity are handled later, per worker.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import hashlib
import json
import multiprocessing
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob

import numpy as np
from tqdm import tqdm

from mejiro.neighbors import Scene, build_models, draw_neighbors
from mejiro.utils import roman_util, util
from mejiro.pipeline.pipeline_helper import PipelineHelper

import logging
logger = logging.getLogger(__name__)


SCRIPT_NAME = '04'
SUPPORTED_INSTRUMENTS = ['roman', 'jwst', 'hwo']

# Populated per-worker by ``_jax_worker_init`` so create_synthetic_image can
# flip use_jax without re-importing jaxtronomy for every lens. Stays None on
# the non-JAX path, which is how the worker knows not to touch lens.use_jax.
_JAXXED_MODELS_SET = None


def _is_deflector_only(name, seed, fraction):
    """Deterministically decide whether a system is rendered deflector-only.

    Keyed on ``seed`` + lens ``name`` (not on list order), so the same system is
    galaxy-only in every band and the choice is stable across ``--resume`` and
    the size-sort/limit reordering step 04 does. The realized fraction is
    approximate (binomial); see ``_03_generate_subhalos.py`` for an exact-count
    index-mask alternative if that is ever required.
    """
    if fraction <= 0.0:
        return False
    if fraction >= 1.0:
        return True
    h = hashlib.md5(f'{seed}_deflector_only_{name}'.encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000 < fraction


def _detector_position(name, seed, possible_positions):
    """Deterministically pick the detector position, and hence the PSF, for a system.

    Keyed on ``seed`` + lens ``name`` like ``_is_deflector_only``, so a system gets the
    same STPSF kernel in every band, on ``--resume``, and on any later re-run.

    This was previously an unseeded ``random.choice``, which left the PSF a system was
    convolved with unreproducible: re-running step 04 with the same ``seed`` assigned
    different kernels, and a resumed run gave newly-rendered systems different kernels
    than the pass that produced their neighbors. The choice was recorded in the
    ``.psfpos.json`` sidecar, so finished datasets were self-documenting, but nothing
    could reproduce them -- and comparing two step-04 runs silently compared two
    different PSFs (see docs/step04_oversampled_rendering.md).

    ``name`` is the ``StrongLens.name``, which is what names the outputs and what
    ``_05_romanisim`` and ``_06_h5_export`` parse uids from. Note ``_is_deflector_only``
    keys on the input *filename* instead; both are stable, so the two simply draw from
    independent streams.

    The modulo makes the distribution over ``possible_positions`` uniform to within the
    hash's own uniformity, which matters because ``_05_romanisim``'s L2 path buckets
    systems by detector position and round-robins batches across those buckets.
    """
    h = hashlib.md5(f'{seed}_detector_position_{name}'.encode()).hexdigest()
    return possible_positions[int(h[:8], 16) % len(possible_positions)]


def _find_galaxy_tables(pipeline, neighbor_models):
    """Paths to step 01a's galaxy tables, if any neighbor model draws from them."""
    if not any(model.uses_galaxy_table for model in neighbor_models):
        return []
    table_dir = pipeline.step_dir('01a')
    paths = sorted(glob(os.path.join(table_dir, 'galaxy_table_*.pkl')))
    if not paths:
        raise FileNotFoundError(f'synthetic_image.neighbors includes a model that needs the galaxy '
                                f'tables from step 01a, and there are none in {table_dir}')
    return paths


def _draw_neighbors(lens, pipeline, synthetic_image_config, neighbor_models, galaxy_table, deflector_only):
    """Draw a system's neighbors: the same ones every time, for a given ``seed`` and lens name."""
    scene = Scene.from_strong_lens(lens, synthetic_image_config['fov_arcsec'], synthetic_image_config['bands'],
                                   galaxy_table=galaxy_table,
                                   galaxy_table_area=pipeline.config['survey']['area'])
    h = hashlib.md5(f"{pipeline.config['seed']}_neighbors_{lens.name}".encode()).hexdigest()
    # deflector-only systems have no arcs to keep clear, but they get the same check. Otherwise large
    # neighbors would only be found near the lens galaxies without arcs, which a classifier could learn.
    neighbors = draw_neighbors(neighbor_models, scene, np.random.default_rng(int(h, 16)),
                               max_shear=synthetic_image_config['neighbors_max_shear'])
    if deflector_only:
        neighbors['lensed'][:] = False  # there's no lensing at all in these
    return neighbors


def main(args):
    start = time.time()

    pipeline = PipelineHelper(args, args.prev_step, SCRIPT_NAME, SUPPORTED_INSTRUMENTS,
                              delete_existing_output=False)
    PipelineHelper.patch_astropy_for_mejiro_v2_pickles()  # remove after re-pickling inputs under mejiro-v3

    synthetic_image_config = pipeline.config['synthetic_image']
    # before any output is deleted, so that a mistake in the config doesn't cost the previous run
    neighbor_models = build_models(synthetic_image_config['neighbors'])
    galaxy_tables = _find_galaxy_tables(pipeline, neighbor_models)

    if not args.resume:
        existing = [p for p in glob(os.path.join(pipeline.output_dir, '**', '*'), recursive=True)
                    if os.path.isfile(p)]
        if existing:
            logger.warning(
                f'Deleting {len(existing)} existing output file(s) in '
                f'{pipeline.output_dir} and rebuilding from scratch. Pass --resume to keep them.'
            )
            util.clear_directory(pipeline.output_dir)

    psf_config = pipeline.config['psf']
    use_jax = pipeline.config['jaxtronomy']['use_jax']

    # 'full' pickles the entire SyntheticImage (current default); 'lightweight'
    # writes a compact .npz used by the romanisim path only.
    serialization = synthetic_image_config['serialization']
    output_ext = '.npz' if serialization == 'lightweight' else '.pkl'

    if use_jax:
        jax_platform = pipeline.config['jaxtronomy']['jax_platform']
        _verify_jax_platform(jax_platform)
        # Co-locate the persistent JIT cache with the outputs so it survives
        # across runs and is shared between all spawn workers.
        compilation_cache_dir = os.path.join(pipeline.output_dir, '.jax_cache')
        os.makedirs(compilation_cache_dir, exist_ok=True)

    if pipeline.instrument_name == 'roman':
        input_pickles = pipeline.retrieve_roman_pickles(prefix='lens', suffix='', extension='.pkl')
        pipeline.create_roman_sca_output_directories()
    else:
        input_pickles = pipeline.retrieve_pickles(prefix='lens', suffix='', extension='.pkl')

    bands = synthetic_image_config['bands']

    def _output_dir_for(input_pickle):
        if pipeline.instrument_name == 'roman':
            sca = pipeline.parse_sca_from_filename(input_pickle)
            return os.path.join(pipeline.output_dir, roman_util.get_sca_string(sca).lower())
        return pipeline.output_dir

    def _lens_name(input_pickle):
        base = os.path.basename(input_pickle)
        assert base.startswith('lens_') and base.endswith('.pkl'), base
        return base[len('lens_'):-len('.pkl')]

    def _is_complete(input_pickle):
        # A lens counts as complete only if every band has a real output file.
        # failed_*.pkl is NOT treated as done -- failed bands are retried.
        out_dir = _output_dir_for(input_pickle)
        name = _lens_name(input_pickle)
        for band in bands:
            if not os.path.exists(os.path.join(out_dir, f'SyntheticImage_{name}_{band}{output_ext}')):
                return False
        return True

    if args.resume:
        total_before = len(input_pickles)
        input_pickles = [p for p in input_pickles if not _is_complete(p)]
        skipped = total_before - len(input_pickles)
        logger.info(
            f'Resuming: {skipped} of {total_before} lens(es) already complete, '
            f'{len(input_pickles)} remaining.'
        )

    count = len(input_pickles)
    if pipeline.limit is not None and pipeline.limit < count:
        logger.info(f'Limiting to {pipeline.limit} lens(es)')
        if args.sequential:
            input_pickles = input_pickles[:pipeline.limit]
        else:
            input_pickles = list(np.random.choice(input_pickles, pipeline.limit, replace=False))
        count = pipeline.limit
    logger.info(f'Processing {count} lens(es)' + (f' with jax_platform={jax_platform!r}' if use_jax else ''))

    oversample = synthetic_image_config['oversample']
    if oversample > 1:
        logger.info(
            f'Rendering at oversample={oversample}: outputs are at 1/{oversample} of the '
            f'detector pixel scale with no pixel integral applied. _05_romanisim bins them '
            f'to detector pixels at each dither\'s true sub-pixel phase; _05_galsim cannot '
            f'consume them.'
        )

    if count == 0:
        logger.info('Nothing to do; exiting.')
        return

    if not args.sequential:
        # Substructured lens pickles are much larger on disk; submit them first
        # to flatten the long tail.
        input_pickles.sort(key=os.path.getsize, reverse=True)

    seed = pipeline.config['seed']
    deflector_only_fraction = synthetic_image_config['deflector_only_fraction']
    if deflector_only_fraction:
        logger.info(
            f'Rendering ~{deflector_only_fraction * 100:.0f}% of systems as deflector-only '
            f'(lens galaxy light only, no source or lensing)'
        )
    if neighbor_models:
        logger.info('Adding neighbors to each scene: ' + ', '.join(map(str, neighbor_models)))

    def _galaxy_table_for(input_pickle):
        # the table that step 01b drew this lens's detector from, whose magnitudes are for it
        if not galaxy_tables:
            return None
        index = 0
        if pipeline.instrument_name == 'roman':
            index = pipeline.detectors.index(pipeline.parse_sca_from_filename(input_pickle))
        return galaxy_tables[index % len(galaxy_tables)]

    tuple_list = [(pipeline, synthetic_image_config, psf_config, input_pickle, serialization,
                   _is_deflector_only(_lens_name(input_pickle), seed, deflector_only_fraction),
                   neighbor_models, _galaxy_table_for(input_pickle))
                  for input_pickle in input_pickles]

    if not use_jax:
        _run_no_jax(pipeline, tuple_list)
    elif jax_platform == 'gpu':
        _run_jax_gpu(pipeline, tuple_list, compilation_cache_dir)
    else:
        _run_jax_cpu(pipeline, tuple_list, compilation_cache_dir)

    stop = time.time()
    execution_time = util.print_execution_time(start, stop, return_string=True)
    util.write_execution_time(execution_time, SCRIPT_NAME,
                              os.path.join(pipeline.pipeline_dir, 'execution_times.json'))


def _verify_jax_platform(jax_platform):
    """Spawn a one-shot subprocess to check ``jax.devices(jax_platform)`` works.

    Importing jax in *this* process would lock its platform for the rest of the
    run; we never want that in main, which only orchestrates workers.
    """
    code = (
        "import logging;"
        "logging.getLogger('jax._src.xla_bridge').setLevel(logging.CRITICAL);"
        "import os, sys;"
        f"os.environ['JAX_PLATFORM_NAME']={jax_platform!r};"
        f"os.environ['JAX_PLATFORMS']={jax_platform!r};"
        "import jax;"
        f"devs=jax.devices({jax_platform!r});"
        "print(len(devs))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, '-c', code],
            capture_output=True, text=True, check=False, timeout=120,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f'Timed out probing jax platform {jax_platform!r}.') from e
    if proc.returncode != 0:
        last = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else '(no stderr)'
        raise RuntimeError(
            f'JAX platform {jax_platform!r} unavailable on this host: {last}'
        )
    logger.info(f"JAX platform {jax_platform!r} ready ({proc.stdout.strip()} device(s))")


def _drive_pool(executor, tuple_list):
    """Submit every task and drain it, tearing the pool down hard on interrupt.

    Deliberately not a ``with`` block. ``Executor.__exit__`` calls
    ``shutdown(wait=True)`` *before* any ``except`` clause out here would run, and
    ``wait=True`` without ``cancel_futures`` drains every queued work item -- so with the
    whole task list already submitted, Ctrl+C blocked until the entire run finished and
    the handler's ``cancel_futures=True`` was dead code.

    Killing the children is also required, not belt-and-braces: they survive SIGINT
    because ``concurrent.futures.process._process_worker`` catches ``BaseException`` per
    task and reports it as a task failure, so each one just picks up the next item.
    """
    try:
        futures = {executor.submit(create_synthetic_image, task): task for task in tuple_list}
        for future in tqdm(as_completed(futures), total=len(futures)):
            future.result()
    except BaseException:
        logger.warning('Interrupted, shutting down workers...')
        # snapshot the workers first: shutdown() sets _processes to None even with wait=False
        processes = list((getattr(executor, '_processes', None) or {}).values())
        executor.shutdown(wait=False, cancel_futures=True)
        for process in processes:
            process.kill()
        raise
    else:
        executor.shutdown(wait=True)


def _run_no_jax(pipeline, tuple_list):
    """Non-JAX path: lenstronomy ray-shooting in a fork-context process pool."""
    _drive_pool(
        ProcessPoolExecutor(max_workers=pipeline.calculate_process_count(len(tuple_list))),
        tuple_list,
    )


def _run_jax_cpu(pipeline, tuple_list, compilation_cache_dir):
    """JAX CPU path: spawn-context process pool, one core-pinned worker per CPU id."""
    workers = pipeline.calculate_process_count(len(tuple_list))
    logger.info(f'Spawning {workers} JAX-CPU worker(s)')

    ctx = multiprocessing.get_context('spawn')
    # Each worker pops one CPU id and pins itself with sched_setaffinity before
    # importing jax, which is what bounds jaxlib's thread pools -- they are sized
    # from the affinity mask.
    cpu_queue = ctx.Queue()
    for cpu in range(workers):
        cpu_queue.put(cpu)
    _drive_pool(
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_jax_worker_init,
            initargs=(pipeline.config, 'cpu', compilation_cache_dir, cpu_queue),
        ),
        tuple_list,
    )


def _run_jax_gpu(pipeline, tuple_list, compilation_cache_dir):
    """JAX GPU path: bucket by lens_model_list signature, run in main process.

    All lenses sharing a signature reuse the same JIT-compiled deflection
    kernel, so unpickling the lens (cheap relative to compilation) up front to
    derive the signature is worth it.
    """
    _jax_worker_init(pipeline.config, 'gpu', compilation_cache_dir, None)

    buckets = defaultdict(list)
    for task in tqdm(tuple_list, desc='Bucketing by lens_model_list'):
        input_pickle = task[3]
        lens = util.unpickle(input_pickle)
        buckets[tuple(lens.lens_model_list)].append(task)

    logger.info(
        f'Bucketed {len(tuple_list)} system(s) into {len(buckets)} '
        f'lens_model_list signature group(s); running sequentially on GPU.'
    )

    with tqdm(total=len(tuple_list)) as pbar:
        for tasks in buckets.values():
            for task in tasks:
                create_synthetic_image(task)
                pbar.update(1)


def _jax_worker_init(config, jax_platform, compilation_cache_dir, cpu_queue):
    """JAX worker setup: pin platform, enable JIT cache, cache JAXXED set.

    Serves both JAX paths: spawn-worker initializer on CPU (``cpu_queue`` holds
    the core ids to pin to), called directly in the main process on GPU
    (``cpu_queue`` is None, no pinning).
    """
    # Spawned workers do not inherit the parent's logging level or warning filters.
    PipelineHelper.configure_logging_and_warnings(config)

    # Spawned workers do not inherit the parent's sys.modules/monkeypatch, so
    # re-apply the mejiro-v2 pickle compatibility shim here before any lens is
    # unpickled.
    PipelineHelper.patch_astropy_for_mejiro_v2_pickles()  # remove after re-pickling inputs under mejiro-v3

    # Pin this worker to a single core before jax is imported below: jaxlib sizes
    # its CPU thread pools from the affinity mask, so this is what bounds load to
    # ~workers. Blocking get: exactly `workers` ids are enqueued before the pool
    # is created, so this cannot deadlock or starve a later worker.
    if cpu_queue is not None:
        os.sched_setaffinity(0, {cpu_queue.get()})

    os.environ['JAX_PLATFORM_NAME'] = jax_platform
    os.environ['JAX_PLATFORMS'] = jax_platform
    # Unconditional assignment: setdefault would silently skip if XLA_FLAGS was
    # inherited from the calling shell, leaving JAX with its default multi-
    # threaded Eigen pool. No-op effects for the GPU path.
    os.environ['XLA_FLAGS'] = ' '.join([
        '--xla_cpu_multi_thread_eigen=false',
        '--xla_force_host_platform_device_count=1',
    ])

    # JAX runs discover_pjrt_plugins() unconditionally on first import and
    # logs the cuda12 plugin's cuInit() failure at ERROR level when no GPU is
    # visible. The failure is caught internally and JAX falls back to CPU, so
    # the traceback is pure noise; silence the bridge logger before importing.
    logging.getLogger('jax._src.xla_bridge').setLevel(logging.CRITICAL)

    import jax
    if compilation_cache_dir:
        jax.config.update('jax_compilation_cache_dir', compilation_cache_dir)
        # Defaults skip caching short compilations / small artifacts; lower
        # thresholds so every jaxtronomy kernel ends up on disk.
        jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
        jax.config.update('jax_persistent_cache_min_entry_size_bytes', 0)

    global _JAXXED_MODELS_SET
    from jaxtronomy.LensModel.profile_list_base import _JAXXED_MODELS
    _JAXXED_MODELS_SET = set(_JAXXED_MODELS)


def _enable_jax_on_lens(lens):
    """Flip ``lens.use_jax[i]`` to True wherever the profile is JAX-supported."""
    lens.use_jax = [m in _JAXXED_MODELS_SET for m in lens.lens_model_list]


def create_synthetic_image(input):
    # Import SyntheticImage lazily so the main process never pulls in
    # lenstronomy's heavy import graph; only workers need it.
    from mejiro.synthetic_image import SyntheticImage

    (pipeline, synthetic_image_config, psf_config, input_pickle, serialization, deflector_only,
     neighbor_models, galaxy_table) = input
    output_ext = '.npz' if serialization == 'lightweight' else '.pkl'

    bands = synthetic_image_config['bands']
    fov_arcsec = synthetic_image_config['fov_arcsec']
    supersampling_compute_mode = synthetic_image_config['supersampling_compute_mode']
    supersampling_factor = synthetic_image_config['supersampling_factor']
    pieces = synthetic_image_config['pieces']
    oversample = synthetic_image_config['oversample']
    num_pix = psf_config['num_pixes'][0]

    lens = util.unpickle(input_pickle)
    if _JAXXED_MODELS_SET is not None:
        _enable_jax_on_lens(lens)

    # At oversample > 1 the grid is already at pixel_scale / oversample, so
    # supersampling_factor now supersamples the surface brightness *within* a subpixel
    # rather than within a detector pixel, and needs choosing on its own terms.
    kwargs_numerics = {
        "supersampling_factor": supersampling_factor,
        "compute_mode": supersampling_compute_mode,
    }

    get_psf_args = {}
    instrument_params = {}

    if pipeline.instrument_name == 'roman':
        divide_up_detector = psf_config['divide_up_detector']
        possible_detector_positions = roman_util.divide_up_sca(divide_up_detector)
        detector_position = _detector_position(lens.name, pipeline.config['seed'],
                                               possible_detector_positions)
        instrument_params['detector'] = pipeline.parse_sca_from_filename(input_pickle)
        instrument_params['detector_position'] = detector_position
        get_psf_args |= instrument_params

        sca_string = roman_util.get_sca_string(instrument_params['detector']).lower()
        output_dir = os.path.join(pipeline.output_dir, sca_string)
    else:
        output_dir = pipeline.output_dir

    neighbors = None
    if neighbor_models:
        neighbors = _draw_neighbors(lens, pipeline, synthetic_image_config, neighbor_models, galaxy_table,
                                    deflector_only)
        neighbors_path = os.path.join(output_dir, f'neighbors_{lens.name}.ecsv')
        neighbors.write(neighbors_path + '.tmp', format='ascii.ecsv', overwrite=True)
        os.replace(neighbors_path + '.tmp', neighbors_path)

    for band in bands:
        output_path = os.path.join(output_dir, f'SyntheticImage_{lens.name}_{band}{output_ext}')
        failed_path = os.path.join(output_dir, f'failed_{lens.name}_{band}.pkl')
        if os.path.exists(output_path):
            continue
        if os.path.exists(failed_path):
            os.remove(failed_path)

        # The kernel has to be sampled at the resolution of the grid it convolves. At
        # oversample=1 that means handing lenstronomy the oversampled kernel and letting
        # it degrade to the detector scale; at oversample>1 the grid is already at the
        # kernel's scale, so it must be used as-is (degrade=False) or the detector pixel
        # response gets folded in twice. Requires a cached kernel at this oversample --
        # add it to psf.oversamples in the config if require_cached raises.
        get_psf_args |= {
            'band': band,
            'oversample': supersampling_factor if oversample == 1 else oversample,
            'num_pix': num_pix,
            'check_cache': True,
            'psf_cache_dir': pipeline.psf_cache_dir,
            'require_cached': True,
            'degrade': oversample == 1,
        }
        kwargs_psf = pipeline.instrument.get_psf_kwargs(**get_psf_args)

        try:
            synthetic_image = SyntheticImage(strong_lens=lens,
                                             instrument=pipeline.instrument,
                                             band=band,
                                             fov_arcsec=fov_arcsec,
                                             instrument_params=instrument_params,
                                             kwargs_numerics=kwargs_numerics,
                                             kwargs_psf=kwargs_psf,
                                             pieces=pieces,
                                             deflector_only=deflector_only,
                                             oversample=oversample,
                                             neighbors=neighbors)
            if serialization == 'lightweight':
                synthetic_image.save_lightweight(output_path)
            else:
                util.pickle(output_path, synthetic_image)
        except Exception as e:
            util.pickle(failed_path, lens)
            logger.warning(
                f'Error creating synthetic image for lens {lens.name} in band {band}: {e}. '
                f'Pickling to {failed_path}'
            )
            return

        if pipeline.instrument_name == 'roman':
            sidecar_path = output_path + '.psfpos.json'
            tmp_path = sidecar_path + '.tmp'
            x, y = instrument_params['detector_position']
            with open(tmp_path, 'w') as f:
                json.dump({
                    'detector_position': [int(x), int(y)],
                    'divide_up_detector': int(divide_up_detector),
                }, f)
            os.replace(tmp_path, sidecar_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate synthetic images")
    parser.add_argument('--config', type=str, required=True, help='Name of the yaml configuration file.')
    parser.add_argument('--data_dir', type=str, required=False, help='Parent directory of pipeline output. Overrides data_dir in config file if provided.')
    parser.add_argument('--prev-step', dest='prev_step', choices=['02', '03'], default='03',
                        help='Pipeline step to read lens pickles from.')
    parser.add_argument('--sequential', action='store_true', default=False,
                        help='Process systems sequentially from the start instead of randomly when limit is imposed.')
    parser.add_argument('--resume', action='store_true', default=False,
                        help='Preserve existing output and skip already-completed items. Default is to delete and rebuild from scratch.')
    args = parser.parse_args()
    main(args)
