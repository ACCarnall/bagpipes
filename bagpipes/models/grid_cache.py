from __future__ import print_function, division, absolute_import

""" An on-disk cache of the stellar and nebular grids after they have been
resampled onto a model's wavelength (and age) sampling.

Setting up a model resamples the raw grids, which are much larger than the
resampled ones (e.g. the BPASS grids have 100,000 wavelength points) and
reading them takes time and memory in every process. With the cache, the
first process to set up a model with a given wavelength sampling saves the
resampled grids, and later ones (e.g. the other processes fitting a
catalogue) load these instead, without reading the raw grids.

The cache is kept in config.grid_cache_dir (by default a "cache" folder in
the grids folder), and can be turned off with config.cache_grids = False.
Each cached file is identified by a hash of everything the resampled grids
depend on (the grid files' names, sizes and modification times, the
wavelength and age sampling, and so on), so a changed input never uses an
out-of-date file. """

import os
import hashlib
import numpy as np

from .. import config


def _file_id(name):
    """ Name, size and modification time of a file in the grids folder. """

    path = os.path.join(config.grid_dir, name)
    try:
        st = os.stat(path)
        return [name, st.st_size, int(st.st_mtime)]

    except OSError:
        return [name]


def cache_key(kind, files, arrays):
    """ A hash identifying resampled grids of a given kind ("stellar" or
    "nebular") made from the grid files named in files with the sampling
    in arrays (a list of numbers or numpy arrays). """

    h = hashlib.sha1()
    h.update(kind.encode())
    for name in files:
        h.update(repr(_file_id(name)).encode())

    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, dtype=float))
        h.update(repr(a.shape).encode())
        h.update(a.tobytes())

    return kind + "_" + h.hexdigest()[:24]


def _path(key):
    return os.path.join(config.grid_cache_dir, key + ".npz")


def load(key):
    """ The cached arrays for key as a dictionary, or None if there are
    none (or the cache is turned off or unreadable). """

    if not getattr(config, "cache_grids", False):
        return None

    try:
        with np.load(_path(key)) as data:
            return {k: data[k] for k in data.files}

    except (OSError, ValueError, KeyError, EOFError):
        return None


def save(key, **arrays):
    """ Save arrays to the cache for key. The file is written under a
    temporary name and then renamed, so processes reading the cache at
    the same time never see a partly written file. Failures (e.g. a
    read-only folder) are ignored, as the cache is only an optimisation. """

    if not getattr(config, "cache_grids", False):
        return

    try:
        os.makedirs(config.grid_cache_dir, exist_ok=True)
        tmp = _path(key) + ".tmp" + str(os.getpid())
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)

        os.replace(tmp, _path(key))

    except OSError:
        pass
