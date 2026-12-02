from __future__ import print_function,  division,  absolute_import

import os
import numpy as np

from astropy.io import fits

from .utils import *
from .models.making import igm_inoue2014

""" BPASS v2.2.1 (binary, IMF slope 1.35, upper mass 300 Msun) version of
config.py, with the matching extended-logU Cloudy nebular grids. Otherwise
identical to config.py. To use it, put it in place of config.py in a copy of
the package (e.g. a copy made of links to the original files).

This file contains all of the configuration variables for Bagpipes.
This includes loading different grids of models into the code, and the
way the spectral sampling for models is constructed. The default values
are a trade-off between speed and accuracy, you may find changing them
negatively affects one or both of these things. """


""" These variables control the wavelength sampling for models. """

# Sets the maximum redshift the code is set up to calculate models for.
max_redshift = 15.

# Sets the R = lambda/dlambda value for spectroscopic outputs.
R_spec = 1000.

# Sets the R = lambda/dlambda value for photometric outputs.
R_phot = 100.

# Sets the R = lambda/dlambda value for other spectral regions.
R_other = 20.


""" These variables control the age sampling for the stellar and nebular
emission models. The stellar models will be automatically rebinned onto
the chosen age grid. The nebular models must be re-computed with Cloudy
if these variables are changed. """

# Sets the default age sampling for stellar models in log10(Gyr).
# Beware: if you change this you need to recompute the nebular models.
age_sampling = np.arange(6., np.log10(cosmo.age(0.).value) + 9., 0.1)

# Set up edge positions for age bins for stellar + nebular models.
age_bins = 10**make_bins(age_sampling, make_rhs=True)[0]
age_bins[0] = 0.
age_bins[-1] = 10**9*cosmo.age(0.).value

# Set up widths for the age bins for the stellar + nebular models.
age_widths = age_bins[1:] - age_bins[:-1]

# Convert the age sampling from log10(Gyr) to Gyr.
age_sampling = 10**age_sampling

# Timescale for the code to calculate SFRs over in years.
sfr_timescale = 10**8  # This is 100 Myr by default

# Whether to keep an on-disk cache of the stellar and nebular grids once
# resampled onto a model's wavelength sampling, so that later models (e.g.
# in other processes fitting a catalogue) don't need the raw grids, and
# where (see bagpipes/models/grid_cache.py).
cache_grids = True
grid_cache_dir = grid_dir + "/cache"


""" These variables tell the code where to find the raw stellar emission
models, as well as some of their basic properties. """

try:
    # Name of the fits file storing the stellar models
    stellar_file = "bpass_2.2.1_bin_imf135_300_stellar_grids.fits"

    # The metallicities of the stellar grids in units of Z_Solar
    metallicities = np.array([0.0005, 0.005, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4,
                              0.5, 0.7, 1., 1.5, 2.])

    # The wavelengths of the grid points in Angstroms
    wavelengths = fits.open(grid_dir + "/" + stellar_file)[-1].data

    # The ages of the grid points in Gyr
    raw_stellar_ages = fits.open(grid_dir + "/" + stellar_file)[-2].data

    # The fraction of stellar mass still living (1 - return fraction).
    # Axis 0 runs over metallicity, axis 1 runs over age.
    # (unlike the BC03 grids, the BPASS table has no column of ages).
    live_frac = fits.open(grid_dir + "/" + stellar_file)[-3].data

    # The raw stellar grids, stored as a FITS HDUList.
    # The different HDUs are the grids at different metallicities.
    # Axis 0 of each grid runs over wavelength, axis 1 over age.
    raw_stellar_grid = fits.open(grid_dir + "/" + stellar_file)[1:-3]

    # Check that metallicities have been updated with the stellar file.
    grids = fits.open(grid_dir + "/" + stellar_file)
    if len(grids) > len(metallicities) + 4:
        print("Warning: More grids found in " + stellar_file
              + " than expected. Check that the metallicities listed in"
              + " bagpipes/config.py are correct.")

    # Set up edge positions for metallicity bins for stellar models.
    metallicity_bins = make_bins(metallicities, make_rhs=True)[0]
    metallicity_bins[0] = 0.
    metallicity_bins[-1] = 10.

except IOError:
    print("Failed to load stellar grids, these should be placed in"
          + " the bagpipes/models/grids/ directory.")


""" These variables tell the code where to find the raw nebular emission
models, as well as some of their basic properties. """

# LogU values for the nebular emission grids.
logU = np.arange(-4., 0.01, 0.5)

# Names of files containing the nebular grids.
neb_cont_file = ("bpass_2.2.1_bin_imf135_300_nebular_cont_grids"
                 "_extended_logU_nograins_cloudy25.fits")
neb_line_file = ("bpass_2.2.1_bin_imf135_300_nebular_line_grids"
                 "_extended_logU_nograins_cloudy25.fits")

try:
    # Names for the emission features to be tracked.
    line_names = np.loadtxt(grid_dir + "/cloudy_lines.txt",
                            dtype="str", delimiter="}")

    # Wavelengths of these emission features in Angstroms.
    line_wavs = np.loadtxt(grid_dir + "/cloudy_linewavs.txt")

    # Ages for the nebular emission grids.
    neb_ages = fits.open(grid_dir
                         + "/" + neb_line_file)[1].data[1:, 0]

    # Wavelengths for the nebular continuum grids.
    neb_wavs = fits.open(grid_dir + "/" + neb_cont_file)[1].data[0, 1:]

    # Grid of line fluxes.
    line_file = fits.open(grid_dir + "/" + neb_line_file)
    line_grid = [line_file[i].data for
                 i in range(len(metallicities) * len(logU) + 1)]

    # Grid of nebular continuum fluxes.
    cont_file = fits.open(grid_dir + "/" + neb_cont_file)
    cont_grid = [cont_file[i].data for
                 i in range(len(metallicities) * len(logU) + 1)]

except (IOError, IndexError):
    print("Failed to load nebular grids, these should be placed in the"
          + " bagpipes/models/grids/ directory.")


""" These variables tell the code where to find the raw dust emission
models, as well as some of their basic properties. """

try:
    # Values of Umin for each of the Draine + Li (2007) dust emission grids.
    umin_vals = np.array([0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 0.80, 1.00,
                          1.20, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00, 7.00, 8.00,
                          10.0, 12.0, 15.0, 20.0, 25.0])

    # Values of qpah for each of the Draine + Li (2007) dust emission grids.
    qpah_vals = np.array([0.10, 0.47, 0.75, 1.12, 1.49, 1.77,
                          2.37, 2.50, 3.19, 3.90, 4.58])

    # Draine + Li (2007) dust emission grids, stored as a FITS HDUList.
    file_umin_only = fits.open(grid_dir + "/dl07_grids_umin_only_no_norm.fits")
    dust_grid_umin_only = [file_umin_only[i].data
                           for i in range(len(qpah_vals) + 1)]

    file_umin_umax = fits.open(grid_dir + "/dl07_grids_umin_umax_no_norm.fits")
    dust_grid_umin_umax = [file_umin_umax[i].data
                           for i in range(len(qpah_vals) + 1)]

except IOError:
    print("Failed to load dust emission grids, these should be placed in the"
          + " bagpipes/models/grids/ directory.")

""" These variables tell the code where to find the raw IGM attenuation
models, as well as some of their basic properties. """

# Redshift points for the IGM grid.
igm_redshifts = np.arange(0.0, max_redshift + 0.01, 0.01)

# Wavelength points for the IGM grid.
igm_wavelengths = np.arange(1.0, 1225.01, 1.0)

# If the IGM grid has not yet been calculated, calculate it now.
if not os.path.exists(grid_dir + "/d_igm_grid_inoue14.fits"):
    igm_inoue2014.make_table(igm_redshifts, igm_wavelengths)

else:
    # Check that the wavelengths and redshifts in the igm file are right
    igm_file = fits.open(grid_dir + "/d_igm_grid_inoue14.fits")

    if len(igm_file) != 4:
        igm_inoue2014.make_table(igm_redshifts, igm_wavelengths)

    else:
        wav_check = np.min(igm_file[2].data == igm_wavelengths)
        z_check = igm_file[3].data.shape[0] == igm_redshifts.shape[0]

        if not wav_check or not z_check:
            igm_inoue2014.make_table(igm_redshifts, igm_wavelengths)

# 2D numpy array containing the IGM attenuation grid.
raw_igm_grid = fits.open(grid_dir + "/d_igm_grid_inoue14.fits")[1].data
