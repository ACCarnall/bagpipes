from __future__ import print_function, division, absolute_import

import numpy as np

from .. import config
from . import grid_cache


class nebular(object):
    """ Allows access to and maniuplation of nebular emission models.
    These must be pre-computed using Cloudy and the relevant set of
    stellar emission models. This has already been done for the default
    stellar models.

    Parameters
    ----------

    wavelengths : np.ndarray
        1D array of wavelength values desired for the stellar models.
    """

    def __init__(self, wavelengths, velshift):
        self.wavelengths = wavelengths
        self.velshift = velshift

        # Resample the grids, or load them from the cache of resampled
        # grids (see grid_cache), stored as they are kept in memory.
        key = grid_cache.cache_key(
            "nebular", [config.neb_cont_file, config.neb_line_file],
            [wavelengths, velshift, config.metallicities, config.logU,
             config.neb_ages, config.neb_wavs, config.line_wavs])
        cached = grid_cache.load(key)

        shape = (config.logU.shape[0], config.metallicities.shape[0],
                 config.neb_ages.shape[0])

        n_wavs = wavelengths.shape[0]
        n_lines = config.line_wavs.shape[0]

        if (cached is not None
                and cached["combined"].shape == shape + (n_wavs,)
                and cached["lines"].shape == shape + (n_lines,)):

            # Views with the original index order (see _reorder)
            self.combined_grid = cached["combined"].transpose(3, 1, 0, 2)
            self.line_grid = cached["lines"].transpose(3, 1, 0, 2)

        else:
            combined_grid, line_grid = self._setup_grids()

            # Store the grids in memory as (logU, metallicity, age,
            # wavelength) for fast matrix products, but keep the same
            # indexing order.
            self.combined_grid = self._reorder(combined_grid)
            self.line_grid = self._reorder(line_grid)

            grid_cache.save(key,
                            combined=self.combined_grid.transpose(2, 1, 3, 0),
                            lines=self.line_grid.transpose(2, 1, 3, 0))

    def _reorder(self, grid):
        """ Reorder grid in memory to (logU, metallicity, age, wavelength),
        return a view with the original index order (wavelength,
        metallicity, logU, age). """

        return np.ascontiguousarray(grid.transpose(2, 1, 3, 0)
                                    ).transpose(3, 1, 0, 2)

    def _setup_grids(self):
        """ Loads Cloudy nebular continuum grid and resamples to the
        input wavelengths. Loads nebular line grids and adds line fluxes
        to the correct pixels in order to create a combined grid. """

        comb_grid = np.zeros((self.wavelengths.shape[0],
                              config.metallicities.shape[0],
                              config.logU.shape[0],
                              config.neb_ages.shape[0]))

        line_grid = np.zeros((config.line_wavs.shape[0],
                              config.metallicities.shape[0],
                              config.logU.shape[0],
                              config.neb_ages.shape[0]))

        for i in range(config.metallicities.shape[0]):
            for j in range(config.logU.shape[0]):

                hdu_index = config.metallicities.shape[0]*j + i + 1

                raw_cont_grid = config.cont_grid[hdu_index]
                raw_line_grid = config.line_grid[hdu_index]

                line_grid[:, i, j, :] = raw_line_grid[1:, 1:].T

                for k in range(config.neb_ages.shape[0]):
                    comb_grid[:, i, j, k] = np.interp(self.wavelengths,
                                                      config.neb_wavs,
                                                      raw_cont_grid[k+1, 1:],
                                                      left=0, right=0)

        # Add the nebular lines to the resampled nebular continuum grid.
        for i in range(config.line_wavs.shape[0]):
            line_wav_shift = config.line_wavs[i]*(1+(self.velshift/(3*10**5)))
            ind = np.abs(self.wavelengths - line_wav_shift).argmin()
            if ind != 0 and ind != self.wavelengths.shape[0]-1:
                width = (self.wavelengths[ind+1] - self.wavelengths[ind-1])/2
                comb_grid[ind, :, :, :] += line_grid[i, :, :, :]/width

        return comb_grid, line_grid

    def spectrum(self, sfh_ceh, t_bc, logU):
        """ Obtain a 1D spectrum for a given star-formation and
        chemical enrichment history, ionization parameter and t_bc.

        parameters
        ----------

        sfh_ceh : numpy.ndarray
            2D array containing the desired star-formation and
            chemical evolution history.

        logU : float
            Log10 of the ionization parameter.

        t_bc : float
            The maximum age at which to include nebular emission.
        """

        return self._interpolate_grid(self.combined_grid, sfh_ceh, t_bc, logU)

    def line_fluxes(self, sfh_ceh, t_bc, logU):
        """ Obtain line fluxes for a given star-formation and
        chemical enrichment history, ionization parameter and t_bc.

        parameters
        ----------

        sfh_ceh : numpy.ndarray
            2D array containing the desired star-formation and
            chemical evolution history.

        logU : float
            Log10 of the ionization parameter.

        t_bc : float
            The maximum age at which to include nebular emission.
        """

        return self._interpolate_grid(self.line_grid, sfh_ceh, t_bc, logU)

    def _interpolate_grid(self, grid, sfh_ceh, t_bc, logU):
        """ Interpolates a chosen grid in logU and collapses over star-
        formation and chemical enrichment history to get 1D models. """

        t_bc *= 10**9

        if logU == config.logU[0]:
            logU += 10**-10

        logU_ind = config.logU[config.logU < logU].shape[0]
        logU_weight = ((config.logU[logU_ind] - logU)
                       / (config.logU[logU_ind] - config.logU[logU_ind-1]))

        index = config.age_bins[config.age_bins < t_bc].shape[0]
        weight = 1 - (config.age_bins[index] - t_bc)/config.age_widths[index-1]

        # Weights for ages younger than t_bc, the age bin containing t_bc
        # is only partially included.
        weights = np.zeros((grid.shape[1], grid.shape[3]))
        weights[:, :index] = sfh_ceh[:, :index]
        weights[:, index-1] *= weight
        weights = weights.ravel()

        # Sum over metallicity and age with a matrix-vector product at
        # the two logU values either side of the requested one.
        grid_logU = grid.transpose(2, 1, 3, 0).reshape(grid.shape[2], -1,
                                                      grid.shape[0])

        spectrum_low_logU = weights @ grid_logU[logU_ind-1]
        spectrum_high_logU = weights @ grid_logU[logU_ind]

        spectrum = (spectrum_high_logU*(1 - logU_weight)
                    + spectrum_low_logU*logU_weight)

        return spectrum
