from __future__ import print_function, division, absolute_import

import os
import warnings
import numpy as np
import torch

from copy import deepcopy

from .. import config
from .. import utils
from ..models.model_galaxy import model_galaxy
from ..models.dust_emission_model import dust_emission
from ..fitting.fitted_model import fitted_model
from ..fitting.prior import prior


# Star-formation history components which can be modelled, with the
# parameter names each accepts (as well as massformed and metallicity).
sfh_params = {"burst": ["age", "tform"],
              "constant": ["age_max", "age_min", "tstart", "tstop"],
              "exponential": ["age", "tstart", "tau", "efolds"],
              "delayed": ["age", "tau"],
              "const_exp": ["age", "tau"],
              "lognormal": ["tmax", "fwhm", "tau", "t0"],
              "dblplaw": ["alpha", "beta", "tau"]}

dust_params = {"Calzetti": ["Av", "eta", "qpah", "umin", "gamma"],
               "Salim": ["Av", "delta", "B", "eta", "qpah", "umin", "gamma"]}

# Spectral calibration and noise models which can be fitted, with the
# options each accepts (polynomial coefficients are "0", "1", ...).
calib_types = {"polynomial_bayesian": [], "polynomial_max_like": ["order"]}
noise_types = {"white_scaled": ["scaling"]}

# Velocity resolution of the bagpipes wavelength grid at R_spec (km/s per
# pixel), as in model_galaxy._calculate_spectrum.
c_kms = 3*10**5


def get_device(device=None):
    """ The torch device for "cpu" or "gpu" (the Apple silicon GPU, or
    an NVIDIA GPU if there is one instead). The default is the CPU, or
    the BAGPIPES_TORCH_DEVICE environment variable if it is set. """

    if device is None:
        device = os.environ.get("BAGPIPES_TORCH_DEVICE") or "cpu"

    if isinstance(device, torch.device):
        return device

    if device == "gpu":
        if torch.backends.mps.is_available():
            return torch.device("mps")

        if torch.cuda.is_available():
            return torch.device("cuda")

        raise ValueError("Bagpipes: device='gpu' was requested, but no GPU "
                         "is available to PyTorch.")

    return torch.device(device)


def _is_prior_key(key):
    return "_prior" in key


def _parameter_model(fit_instructions):
    """ A fitted_model with no galaxy, used for the list of fitted
    parameters and their priors. """

    pm = fitted_model.__new__(fitted_model)
    pm.fit_instructions = deepcopy(fit_instructions)
    pm.model_components = deepcopy(fit_instructions)
    pm._process_fit_instructions()
    pm.prior = prior(pm.limits, pm.pdfs, pm.hyper_params)

    return pm


def _sfh_func(name):
    """ The SFH function name for a component, e.g. "burst2" uses burst. """

    if name in sfh_params:
        return name

    if name[:-1] in sfh_params:
        return name[:-1]

    return None


def _interp_weights(x, vals):
    """ Linear interpolation weights (n_models, n_vals) for values x on a
    grid of vals, as in bagpipes chemical_enrichment_history.delta
    (clamped at the ends). """

    n = vals.shape[0]
    hi = np.clip(np.searchsorted(vals, x), 1, n - 1)
    w_hi = np.clip((x - vals[hi-1])/(vals[hi] - vals[hi-1]), 0., 1.)

    out = np.zeros((x.shape[0], n))
    rows = np.arange(x.shape[0])
    out[rows, hi] += w_hi
    out[rows, hi-1] += 1. - w_hi

    return out


class photometric_model(object):
    """ A PyTorch version of the bagpipes model_galaxy photometry and
    spectroscopy, for a given set of fit_instructions, filters and/or
    spectral wavelengths, which evaluates batches of models at once, on
    the CPU or a GPU (e.g. Apple silicon).

    The grids are set up with the bagpipes numpy code, so are identical
    to those bagpipes uses. Quantities with one value per model (those
    depending on redshift, interpolation weights etc.) are calculated
    with numpy in 64-bit precision, and the large arrays (spectra, star-
    formation histories) with PyTorch in the chosen precision.

    In 32-bit precision, fluxes are handled in units of flux_unit (in
    erg/s/cm^2/A) internally, as squares of fluxes in erg/s/cm^2/A are
    too small to represent.

    Parameters
    ----------

    fit_instructions : dict
        Bagpipes fit_instructions. Parameters given as tuples are fitted,
        and the model takes their values as a vector, in the order of
        photometric_model.params (the same order as bagpipes uses).

    filt_list : list - optional
        List of filter curve files, as for bagpipes.galaxy. None for no
        photometry.

    spec_wavs : array_like - optional
        Observed wavelengths of the spectrum in Angstroms, as for
        bagpipes.galaxy. None for no spectrum. The spectrum is modelled as
        in model_galaxy._calculate_spectrum, with optional velocity
        dispersion ("veldisp") and resolution curve ("R_curve") in
        fit_instructions (fitting the resolution calibration is not
        supported).

    spec_units : str - optional
        Units of the model spectrum, "ergscma" (the default) or "mujy".

    device : str - optional
        Where to evaluate the model, "cpu" (the default) or "gpu" (the
        GPU: tested only on Apple silicon, but should also work on NVIDIA
        GPUs). The default can be set with the
        BAGPIPES_TORCH_DEVICE environment variable.

    dtype : torch.dtype or str - optional
        torch.float32 or torch.float64 (or "float32" or "float64"). The
        default is float32 on a GPU
        (Apple GPUs don't support float64) and float64 on the CPU. The
        default can be set with the BAGPIPES_TORCH_DTYPE environment
        variable ("float32" or "float64").

    flux_unit : float - optional
        Internal flux unit in erg/s/cm^2/A.
    """

    def __init__(self, fit_instructions, filt_list=None, spec_wavs=None,
                 spec_units="ergscma", device=None, dtype=None,
                 flux_unit=1e-20):

        self.fit_instructions = deepcopy(fit_instructions)
        self.filt_list = filt_list
        self.spec_wavs = (None if spec_wavs is None
                          else np.asarray(spec_wavs, dtype=float))
        self.spec_units = spec_units
        self.flux_unit = flux_unit

        self.has_phot = filt_list is not None
        self.has_spec = self.spec_wavs is not None

        if not (self.has_phot or self.has_spec):
            raise ValueError("Bagpipes: give filt_list and/or spec_wavs.")

        if spec_units not in ["ergscma", "mujy"]:
            raise ValueError("Bagpipes: spec_units must be ergscma or mujy.")

        self.device = get_device(device)

        if dtype is None and os.environ.get("BAGPIPES_TORCH_DTYPE"):
            dtype = getattr(torch, os.environ["BAGPIPES_TORCH_DTYPE"])

        if dtype is None:
            dtype = (torch.float64 if self.device.type == "cpu"
                     else torch.float32)

        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)

        self.dtype = dtype

        # Below this (natural) log of the SFR relative to its peak, the
        # dblplaw SFR is set to zero, avoiding very small (denormal)
        # numbers, which are slow.
        self._log_sfr_min = -700. if dtype == torch.float64 else -80.

        self._check_scope()

        pm = _parameter_model(self.fit_instructions)

        if len(pm.mirror_pars) > 0 or any("dirichlet" in p for p in pm.params):
            raise NotImplementedError("Bagpipes: mirrored and Dirichlet "
                                      "parameters are not supported.")

        self.params = list(pm.params)
        self.ndim = len(self.params)
        self.limits = list(pm.limits)
        self.pdfs = list(pm.pdfs)
        self.hyper_params = list(pm.hyper_params)

        self._setup_arrays()

    def _tensor(self, x, dtype=None):
        return torch.as_tensor(np.asarray(x), device=self.device,
                               dtype=self.dtype if dtype is None else dtype)

    def _check_scope(self):
        """ Raise an error for any component or option not supported. """

        fi = self.fit_instructions
        self.sfh_comps = []

        for key, val in fi.items():
            if _is_prior_key(key):
                continue

            if key == "redshift":
                continue

            elif key == "veldisp":
                if not self.has_spec:
                    raise ValueError("Bagpipes: veldisp needs spec_wavs.")

            elif key == "R_curve":
                if not self.has_spec:
                    raise ValueError("Bagpipes: R_curve needs spec_wavs.")

            elif key in ["calib", "noise"]:
                types = calib_types if key == "calib" else noise_types
                if val.get("type") not in types:
                    raise NotImplementedError("Bagpipes: " + key + " type "
                                              + str(val.get("type"))
                                              + " is not supported (only "
                                              + ", ".join(types) + ").")

                for k in val:
                    if (k != "type" and not _is_prior_key(k)
                            and k not in types[val["type"]]
                            and not (key == "calib" and k.isdigit())):
                        raise NotImplementedError("Bagpipes: " + key + ":" + k
                                                  + " is not supported.")

            elif key == "t_bc":
                if isinstance(val, tuple) or val != 0.01:
                    raise NotImplementedError("Bagpipes: only t_bc = 0.01 "
                                              "is supported.")

            elif key == "nebular":
                for k, v in val.items():
                    if _is_prior_key(k) or k == "logU":
                        continue

                    if k in ["fesc", "velshift"] and v == 0.:
                        continue

                    raise NotImplementedError("Bagpipes: nebular:" + k
                                              + " is not supported.")

            elif key == "dust":
                if val.get("type") not in dust_params:
                    raise NotImplementedError("Bagpipes: only Calzetti and "
                                              "Salim dust are supported.")

                for k in val:
                    if (k != "type" and not _is_prior_key(k)
                            and k not in dust_params[val["type"]]):
                        raise NotImplementedError("Bagpipes: dust:" + k
                                                  + " is not supported.")

            elif _sfh_func(key) is not None and isinstance(val, dict):
                allowed = (sfh_params[_sfh_func(key)]
                           + ["massformed", "metallicity"])
                for k in val:
                    if not _is_prior_key(k) and k not in allowed:
                        raise NotImplementedError("Bagpipes: " + key + ":" + k
                                                  + " is not supported.")

                self.sfh_comps.append(key)

            else:
                raise NotImplementedError("Bagpipes: " + key + " is not "
                                          "supported.")

        if len(self.sfh_comps) == 0:
            raise ValueError("Bagpipes: no star-formation history components.")

        z = fi["redshift"]
        z_max = z[1] if isinstance(z, tuple) else z
        if z_max > config.max_redshift:
            raise ValueError("Bagpipes: the redshift range goes above "
                             "max_redshift in bagpipes/config.py ("
                             + str(config.max_redshift) + "), please "
                             "increase it.")

        self.nebular = "nebular" in fi
        self.dust = "dust" in fi
        self.dust_type = fi["dust"]["type"] if self.dust else None

    def _reference_components(self):
        """ fit_instructions with each fitted parameter set to the middle
        of its prior range, used to set up a numpy model_galaxy. """

        ref = deepcopy(self.fit_instructions)
        for key, val in ref.items():
            if isinstance(val, tuple):
                ref[key] = 0.5*(val[0] + val[1])

            elif isinstance(val, dict):
                for k, v in val.items():
                    if isinstance(v, tuple):
                        val[k] = 0.5*(v[0] + v[1])

        return ref

    def _setup_arrays(self):
        """ Set up all fixed arrays with the bagpipes numpy classes.

        With photometry, the model wavelengths are those bagpipes uses
        for photometry alone (uniform in log wavelength over the filters,
        which the fast filter integration needs). With a spectrum, the
        wavelengths bagpipes uses for a spectrum alone are appended (or
        used on their own if there is no photometry). Everything which
        depends on wavelength is calculated on both parts at once; the
        luminosity integrals for dust energy balance use the first part
        only. """

        ref = self._reference_components()
        for key in ["calib", "noise"]:
            ref.pop(key, None)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.has_phot:
                mg = model_galaxy(ref, filt_list=self.filt_list,
                                  phot_units="ergscma")

            else:
                mg = model_galaxy(ref, spec_wavs=self.spec_wavs,
                                  spec_units="ergscma")

            # The models whose wavelengths make up the wavelength axis
            mgs = [mg]
            if self.has_phot and self.has_spec:
                mgs.append(model_galaxy(ref, spec_wavs=self.spec_wavs,
                                        spec_units="ergscma"))

        def cat(f):
            """ A wavelength-dependent array, on all parts of the axis. """
            return np.concatenate([f(m) for m in mgs], axis=-1)

        self.wavelengths = mg.wavelengths
        self._wavs_all = cat(lambda m: m.wavelengths)
        n_wav = self.wavelengths.shape[0]
        n_all = self._wavs_all.shape[0]

        # Integration weights over the first part only (energy balance)
        trap = np.zeros(n_all)
        trap[:n_wav] = mg._trap_weights
        self._trap_weights = self._tensor(trap)

        # Star-formation history age sampling
        sfh = mg.sfh
        self._ages_np = sfh.ages
        self._ages = self._tensor(sfh.ages)
        self._age_widths = self._tensor(sfh.age_widths)
        self._n_age_bins = config.age_bins.shape[0] - 1

        # Matrix summing (sfr*age_widths) on the SFH age sampling into the
        # SSP age bins, as the bincount in star_formation_history.update.
        binning = np.zeros((sfh.ages.shape[0], self._n_age_bins))
        rows = np.flatnonzero(sfh.age_bin_mask)
        binning[rows, sfh.age_bin_inds] = 1.
        self._binning = self._tensor(binning*sfh.age_widths[:, None])

        # The same, with the age widths as a last column (for the mass
        # formed, the integral of the SFR).
        self._binning_norm = self._tensor(
            np.c_[binning*sfh.age_widths[:, None], sfh.age_widths])

        # Stellar grid, and weights splitting each age bin between the
        # populations younger (birth clouds) and older than t_bc.
        t_bc = 0.01*10**9
        grid_T = cat(lambda m: m.stellar.grid_T)
        self._grid_T = self._tensor(grid_T)

        # Integrals of the grid spectra over wavelength (in 64-bit), for
        # the luminosity absorbed by dust (energy balance).
        self._grid_int = self._tensor(grid_T @ trap)
        self._grid_int_bc = self._grid_int

        index = config.age_bins[config.age_bins < t_bc].shape[0]
        old_weight = (config.age_bins[index] - t_bc)/config.age_widths[index-1]
        if index == 0:
            index += 1

        n_ages = config.age_sampling.shape[0]
        young = np.zeros(n_ages)
        old = np.zeros(n_ages)
        young[:index] = 1.
        young[index-1] *= (1. - old_weight)
        old[index-1:] = 1.
        old[index-1] *= old_weight
        self._young_mask = self._tensor(young)
        self._old_mask = self._tensor(old)

        # Nebular grids, only the ages younger than t_bc are used.
        if self.nebular:
            index = config.age_bins[config.age_bins < t_bc].shape[0]
            weight = (1 - (config.age_bins[index] - t_bc)
                      / config.age_widths[index-1])
            neb_mask = np.ones(index)
            neb_mask[-1] = weight
            self._neb_index = index
            self._neb_mask = self._tensor(neb_mask)

            def neb(m):
                grid = m.nebular.combined_grid.transpose(2, 1, 3, 0)
                grid = grid[:, :, :index, :]
                return grid.reshape(-1, m.wavelengths.shape[0])

            neb_grid = cat(neb)
            self._neb_grid = self._tensor(neb_grid)
            self._lyc_mask = self._tensor(self._wavs_all < 912.,
                                          dtype=torch.bool)

            # Ionizing photons are absorbed in the birth clouds
            self._grid_int_bc = self._tensor(
                (grid_T*(self._wavs_all >= 912.)) @ trap)
            self._neb_int = self._tensor(neb_grid @ trap)

        # Dust attenuation curves
        if self.dust:
            if self.dust_type == "Calzetti":
                self._A_cont = self._tensor(cat(lambda m: m.dust_atten.A_cont))

            else:
                self._A_calz = self._tensor(
                    cat(lambda m: m.dust_atten.A_cont_calz))
                self._log_wavs = self._tensor(
                    cat(lambda m: m.dust_atten._log_wavs))
                self._drude = self._tensor(
                    cat(lambda m: m.dust_atten._drude_cont))

        # IGM transmission as (redshift, wavelength)
        self._igm_z = np.asarray(config.igm_redshifts)
        self._igm_grid_np = np.ascontiguousarray(cat(lambda m: m.igm.grid.T))

        if self.dust:
            self._setup_dust_emission(mg, cat)

        # Filter curves and integration weights
        if self.has_phot:
            fs = mg.filter_set
            self._filt_array = self._tensor(fs.filt_array)
            self._widths_wavs = np.asarray(fs.widths_wavs)
            self._setup_uniform_filters(fs)

            if self.nebular:
                self._setup_line_photometry(mg)

        # Spectrum: the part of the wavelength axis it uses
        if self.has_spec:
            self._setup_spectrum(n_all - mgs[-1].wavelengths.shape[0])

        # Where each parameter's value comes from: the parameter vector or
        # a fixed value in fit_instructions.
        self._layout = []
        for key, val in self.fit_instructions.items():
            if isinstance(val, dict):
                for k, v in val.items():
                    if _is_prior_key(k) or isinstance(v, str):
                        continue

                    name = key + ":" + k
                    src = self.params.index(name) if name in self.params else v
                    self._layout.append((key, k, src))

            elif not _is_prior_key(key) and key != "R_curve":
                src = self.params.index(key) if key in self.params else val
                self._layout.append((None, key, src))

    def _setup_uniform_filters(self, fs):
        """ Set up the fast filter integration. Over all wavelengths the
        filters can see (for redshifts up to config.max_redshift), the
        bagpipes wavelength grid has a constant ratio between pixels, so
        redshifting is a shift by a whole number of pixels plus the same
        fraction of a pixel everywhere. """

        wavs = self.wavelengths
        ratio = 1. + 0.5/config.R_phot

        # Runs of pixels u0 to u1 with this constant ratio between them
        uniform = np.isclose(wavs[1:]/wavs[:-1], ratio, rtol=1e-12, atol=0.)
        edges = np.flatnonzero(np.diff(np.concatenate([[0],
                                                       uniform.astype(int),
                                                       [0]])))
        runs = edges.reshape(-1, 2)

        # The run must cover all rest-frame wavelengths the filters can
        # see (down to min_phot_wav/(1 + max_redshift)), and contain all
        # non-zero rows of the filter curves.
        lo_needed = fs.min_phot_wav/(1. + config.max_redshift)
        filt = np.asarray(fs.filt_array)
        nonzero = np.flatnonzero(np.any(filt > 0., axis=1))

        ok = [(u0, u1) for u0, u1 in runs
              if wavs[u0] <= lo_needed and wavs[u1] >= fs.max_phot_wav
              and nonzero[0] >= u0 and nonzero[-1] <= u1]

        if len(ok) == 0:
            raise ValueError("Bagpipes: unexpected wavelength sampling, the "
                             "fast filter integration cannot be used.")

        u0, u1 = ok[0]

        n_wav = wavs.shape[0]
        self._log_ratio = np.log(ratio)
        self._ratio = ratio
        self._max_shift = (int(np.log1p(config.max_redshift)/self._log_ratio)
                           + 2)

        # Rest-frame pixels below the uniform run never fall within a
        # filter, and are excluded (their shifted rows would be wrong).
        weights = self._widths_wavs*(np.arange(n_wav) >= u0)

        # Only observed pixels where the filters are non-zero are needed,
        # and only the rest-frame pixels which can be shifted onto them:
        # spec_lo to obs_hi. If spec_lo would be below zero, zeros are put
        # before the spectrum (pad).
        obs_lo, obs_hi = nonzero[0], nonzero[-1]
        lo = obs_lo - self._max_shift - 1
        self._spec_lo = int(max(lo, 0))
        self._spec_hi = int(obs_hi + 1)
        self._pad = int(max(-lo, 0))
        self._obs_inds = torch.arange(obs_lo, obs_hi + 1, device=self.device)
        filt_sub = filt[obs_lo:obs_hi + 1]
        self._filt_sub = self._tensor(filt_sub)
        self._weights_sub = self._tensor(weights[self._spec_lo:self._spec_hi])

        # Filter normalisations for each shift, from the integration
        # weights shifted by shift (low) and shift + 1 (high) pixels.
        obs = np.arange(obs_lo, obs_hi + 1)
        shifts = np.arange(self._max_shift + 1)
        j = obs[None, :] - shifts[:, None]
        w_low = np.where(j >= 0, weights[np.clip(j, 0, n_wav - 1)], 0.)
        w_high = np.where(j >= 1, weights[np.clip(j - 1, 0, n_wav - 1)], 0.)
        self._norm_low = self._tensor(w_low @ filt_sub)
        self._norm_high = self._tensor(w_high @ filt_sub)

        # IGM transmission, only for the rest-frame pixels it affects
        # (below Lyman alpha) within spec_lo to spec_hi.
        affected = np.flatnonzero(np.any(self._igm_grid_np[:, :n_wav] != 1.,
                                         axis=0))
        self._igm_hi = int(affected[-1]) + 1 if len(affected) else 0
        self._igm_n = int(max(self._igm_hi - self._spec_lo, 0))
        self._igm_sub = self._tensor(
            self._igm_grid_np[:, self._spec_lo:self._igm_hi])

    def _setup_spectrum(self, offset):
        """ Set up the model spectrum, as model_galaxy._calculate_spectrum:
        the rest-frame spectrum is broadened by the velocity dispersion
        (a Gaussian of fixed width in pixels), redshifted and resampled
        (as SpectRes) onto the observed wavelengths, or if R_curve is
        given, onto a grid with oversample pixels per resolution element,
        broadened by a fixed Gaussian there, then resampled onto the
        observed wavelengths. offset is where the spectrum's part of the
        wavelength axis starts. """

        fi = self.fit_instructions
        spec_wavs = self.spec_wavs
        self._vres = c_kms/config.R_spec/2.

        # Largest velocity dispersion kernel (half-width in pixels)
        if "veldisp" in fi:
            v = fi["veldisp"]
            v_max = v[1] if isinstance(v, tuple) else v
            self._k_max = 4*int(v_max/self._vres + 1)

        else:
            self._k_max = 0

        # Wavelengths the redshifted spectrum is first resampled onto
        if "R_curve" in fi:
            R_curve = np.asarray(fi["R_curve"], dtype=float)
            oversample = 4
            k_size = 4*int(oversample/2.35 + 1)
            pad = max(0.05, 1.2*(k_size + 2)/oversample/np.min(R_curve[:, 1]))
            x = [(1. - pad)*spec_wavs[0]]
            while x[-1] < (1. + pad)*spec_wavs[-1]:
                R_val = np.interp(x[-1], R_curve[:, 0], R_curve[:, 1])
                x.append(x[-1] + x[-1]/R_val/oversample)

            r_wavs = np.array(x)
            sigma = oversample/2.35
            k = 4*int(sigma + 1)
            x_k = np.arange(-k, k + 1)
            kernel = np.exp(-x_k**2/(2*sigma**2))
            kernel /= np.trapezoid(kernel)
            self._r_kernel = self._tensor(kernel[None, None, :])
            self._r_k = k

            # Fixed resampling from the broadened grid (trimmed by k at
            # each end) onto the observed wavelengths.
            self._final_rebin = self._fixed_rebin(r_wavs[k:-k], spec_wavs)
            target = r_wavs

        else:
            self._r_kernel = None
            target = spec_wavs

        self._target_edges = _make_bins(target)

        # Rest-frame wavelengths needed for all redshifts in the prior,
        # with room for the velocity dispersion kernel and bin edges.
        z = fi["redshift"]
        z_min, z_max = (z if isinstance(z, tuple) else (z, z))
        wavs = self._wavs_all[offset:]
        lo = self._target_edges[0]/(1. + z_max)
        hi = self._target_edges[-1]/(1. + z_min)
        a = max(int(np.searchsorted(wavs, lo)) - 2 - self._k_max, 0)
        b = min(int(np.searchsorted(wavs, hi)) + 2 + self._k_max,
                wavs.shape[0])
        self._slo, self._shi = offset + a, offset + b

        # Pixels after the velocity dispersion (trimmed by k_max at each
        # end), and their bin edges.
        k = self._k_max
        centres = wavs[a + k:b - k]
        if centres[0] > lo or centres[-1] < hi:
            raise ValueError("Bagpipes: the model wavelengths do not cover "
                             "the spectrum for all redshifts in the prior.")

        edges = _make_bins(centres)
        self._old_edges_np = edges
        self._rebin_dtype = (torch.float32 if self.device.type == "mps"
                             else torch.float64)
        self._old_edges = self._tensor(edges, self._rebin_dtype)
        self._old_widths = self._tensor(np.diff(edges), self._rebin_dtype)
        self._new_edges = self._tensor(self._target_edges, self._rebin_dtype)

        # IGM transmission over the pixels it affects in this range
        igm_part = self._igm_grid_np[:, self._slo:self._shi]
        affected = np.flatnonzero(np.any(igm_part != 1., axis=0))
        self._igm_spec_n = int(affected[-1]) + 1 if len(affected) else 0
        self._igm_spec = self._tensor(igm_part[:, :self._igm_spec_n])

        # Conversion to microJanskys
        if self.spec_units == "mujy":
            self._mujy = self._tensor(1./(10**-29*2.9979*10**18/spec_wavs**2))

    def _fixed_rebin(self, old_wavs, new_wavs):
        """ SpectRes resampling between fixed wavelength grids, as indices
        and weights of the old pixels in each new pixel (n_new, n_max). """

        old_edges, new_edges = _make_bins(old_wavs), _make_bins(new_wavs)
        start = np.searchsorted(old_edges, new_edges[:-1], side="right") - 1
        stop = np.searchsorted(old_edges, new_edges[1:], side="left") - 1
        n_max = int(np.max(stop - start)) + 1

        inds = np.zeros((new_wavs.shape[0], n_max), dtype=int)
        weights = np.zeros((new_wavs.shape[0], n_max))
        for i in range(new_wavs.shape[0]):
            if (new_edges[i] < old_edges[0] or new_edges[i+1] > old_edges[-1]):
                continue

            for m, j in enumerate(range(start[i], stop[i] + 1)):
                overlap = (min(old_edges[j+1], new_edges[i+1])
                           - max(old_edges[j], new_edges[i]))
                inds[i, m] = j
                weights[i, m] = overlap/(new_edges[i+1] - new_edges[i])

        return self._tensor(inds, torch.long), self._tensor(weights)

    def _setup_line_photometry(self, mg):
        """ Set up the exact emission line photometry, as in bagpipes
        model_galaxy._setup_line_photometry: each line's contribution to
        the photometry through its pixel is replaced with the exact one,
        at the line's wavelength. """

        lp = mg._line_phot
        sel, ind = lp["sel"], lp["ind"]

        # Line luminosity grid, in the same row order as _neb_grid
        grid = mg.nebular.line_grid.transpose(2, 1, 3, 0)
        grid = grid[:, :, :self._neb_index, :]
        self._line_grid = self._tensor(grid[..., sel].reshape(-1,
                                                              sel.shape[0]))

        self._line_ind = self._tensor(ind, torch.long)
        self._line_wavs = self._tensor(lp["wavs"])
        self._line_pix_weight = self._tensor(lp["pix_weight"])

        # Dust attenuation curves at the line wavelengths
        if self.dust:
            if self.dust_type == "Calzetti":
                self._A_line = self._tensor(mg.dust_atten.A_line[sel])

            else:
                self._A_line_calz = self._tensor(
                    mg.dust_atten.A_line_calz[sel])
                self._log_line_wavs = self._tensor(
                    mg.dust_atten._log_line_wavs[sel])
                self._drude_line = self._tensor(mg.dust_atten._drude_line[sel])

        # IGM transmission (redshift, line) at the exact line wavelengths
        # and at the lines' pixels.
        self._igm_line = self._tensor(np.ascontiguousarray(lp["igm"].grid.T))
        self._igm_line_pix = self._tensor(self._igm_grid_np[:, ind])

        # Filter curves on a fine grid, uniform in log wavelength (step
        # d), for the transmission at the observed line wavelengths. The
        # grid extends beyond the curves with zeros.
        fs = mg.filter_set
        d = 1e-5
        lo = min(fs.filt_dict[f][0, 0] for f in fs.filt_list)
        hi = max(fs.filt_dict[f][-1, 0] for f in fs.filt_list)
        log_lo = np.log(lo) - 2*d
        fine = np.exp(np.arange(log_lo, np.log(hi) + 3*d, d))
        table = np.zeros((fine.shape[0], len(fs.filt_list)))
        for i, filt in enumerate(fs.filt_list):
            curve = fs.filt_dict[filt]
            table[:, i] = np.interp(fine, curve[:, 0], curve[:, 1], left=0,
                                    right=0)

        self._fine_filt = self._tensor(table)

        # The fine table, the model's filter array and a row of zeros, as
        # one table (see _line_photometry_correction).
        self._line_table = self._tensor(np.concatenate(
            [table, mg.filter_set.filt_array, np.zeros((1, table.shape[1]))]))
        self._fine_step = d
        self._line_fine_pos = self._tensor((np.log(lp["wavs"]) - log_lo)/d)

    def _setup_dust_emission(self, mg, cat):
        """ Dust emission spectrum on the whole wavelength axis (cat joins
        its parts, see _setup_arrays), pre-computed if its parameters are
        fixed, otherwise the grids resampled to the model wavelengths. """

        d = self.fit_instructions["dust"]
        fixed = all(not isinstance(d.get(k, 0.), tuple)
                    for k in ["qpah", "umin", "gamma"])

        if fixed:
            # The spectrum on the whole axis, normalised (as bagpipes) to a
            # unit integral over the first part.
            args = (d.get("qpah", 2.), d.get("umin", 1.), d.get("gamma", 0.01))
            spec = dust_emission(self._wavs_all).spectrum(*args)
            n_wav = self.wavelengths.shape[0]
            spec = spec/(spec[:n_wav] @ mg._trap_weights)
            self._dust_em_fixed = self._tensor(spec)
            return

        self._dust_em_fixed = None
        de = mg.dust_emission
        wavs = self._wavs_all

        def resample(grids):
            out = np.zeros((len(grids), grids[1].shape[1], wavs.shape[0]))
            for i in range(1, len(grids)):
                for j in range(grids[i].shape[1]):
                    out[i, j] = np.interp(wavs, de.grid_wavs, grids[i][:, j],
                                          left=0., right=0.)
            return out

        self._dust_only = self._tensor(resample(de.grid_umin_only))
        self._dust_umax = self._tensor(resample(de.grid_umin_umax))
        self._qpah_vals = np.asarray(config.qpah_vals)
        self._umin_vals = np.asarray(config.umin_vals)

    # ---------------------------------------------------------------
    # Model evaluation
    # ---------------------------------------------------------------

    def photometry(self, theta):
        """ Model photometry in erg/s/cm^2/A for parameter vectors theta
        (n_models, ndim) or (ndim,), as numpy arrays, and whether each
        model is unphysical. """

        theta = np.asarray(theta, dtype=float)
        single = theta.ndim == 1
        phot, unphysical = self.photometry_scaled(np.atleast_2d(theta))
        phot = phot.cpu().double().numpy()*self.flux_unit
        unphysical = unphysical.cpu().numpy()

        if single:
            return phot[0], unphysical[0]

        return phot, unphysical

    def _components(self, theta):
        """ Model components with values from theta (numpy arrays with one
        value per model) or fit_instructions. """

        n = theta.shape[0]
        mc = {}
        for comp, key, src in self._layout:
            if isinstance(src, int):
                value = theta[:, src]

            else:
                value = np.full(n, float(src))

            if comp is None:
                mc[key] = value

            else:
                mc.setdefault(comp, {})[key] = value

        for comp in self.fit_instructions:
            if isinstance(self.fit_instructions[comp], dict):
                for k, v in self.fit_instructions[comp].items():
                    if isinstance(v, str):
                        mc.setdefault(comp, {})[k] = v

        return mc

    def _sfr_inputs(self, func, p, aou, b, c):
        """ Per-model quantities (numpy) for the SFR of one component,
        added to the upload batch b with names prefixed by c, and whether
        each model is unphysical. aou is the age of the Universe in years
        (one value per model). """

        unphysical = np.zeros(aou.shape[0], dtype=bool)

        if func == "burst":
            age = p["age"]*1e9 if "age" in p else aou - p["tform"]*1e9
            ind = np.argmin(np.abs(self._ages_np[None, :] - age[:, None]),
                            axis=1)
            b.add_int(c + "ind", ind)

        elif func == "constant":
            if "age_min" in p:
                if isinstance(p["age_max"], str):
                    age_max = aou

                else:
                    age_max = p["age_max"]*1e9

                age_min = p["age_min"]*1e9

            else:
                age_max = aou - p["tstart"]*1e9
                age_min = aou - p["tstop"]*1e9

            b.add(c + "age_min", age_min)
            b.add(c + "age_max", age_max)

        elif func in ["exponential", "delayed", "const_exp"]:
            if "age" in p:
                age = p["age"]*1e9

            else:
                age = aou - p["tstart"]*1e9

            if "tau" in p:
                tau = p["tau"]*1e9

            else:
                tau = age/p["efolds"]

            b.add(c + "age", age)
            b.add(c + "tau", tau)

        elif func == "lognormal":
            if "tmax" in p:
                # Analytic solution of the equations bagpipes solves
                # numerically for tau and t0.
                tmax, fwhm = p["tmax"]*1e9, p["fwhm"]*1e9
                tau = np.arcsinh(fwhm/(2*tmax))/np.sqrt(2*np.log(2.))
                t0 = np.log(tmax) + tau**2

            else:
                tau, t0 = p["tau"], p["t0"]

            b.add(c + "tau", tau)
            b.add(c + "t0", t0)

        elif func == "dblplaw":
            b.add(c + "alpha", p["alpha"])
            b.add(c + "beta", p["beta"])
            b.add(c + "inv_tau", 1./(p["tau"]*1e9))
            unphysical = p["tau"]*1e9 > 1.5*aou

        return unphysical

    def _sfr(self, func, t, c, n):
        """ Unnormalised SFR (n_models, n_ages) on the SFH age sampling for
        one component, from the uploaded per-model values t. """

        ages = self._ages[None, :]
        aou = t["aou"]

        if func == "burst":
            sfr = torch.zeros((n, self._ages.shape[0]), device=self.device,
                              dtype=self.dtype)
            sfr[torch.arange(n, device=self.device), t[c + "ind"][:, 0]] = 1.

        elif func == "constant":
            sfr = ((ages > t[c + "age_min"])
                   & (ages < t[c + "age_max"])).to(self.dtype)

        elif func in ["exponential", "delayed", "const_exp"]:
            age = t[c + "age"]
            mask = ages < age
            time_ = torch.where(mask, age - ages, torch.zeros_like(ages))
            e = torch.exp(-time_/t[c + "tau"])

            if func == "delayed":
                sfr = torch.where(mask, time_*e, torch.zeros_like(time_))

            else:
                sfr = torch.where(mask, e, torch.zeros_like(time_))

            if func == "const_exp":
                sfr = torch.where((ages > age) & (ages < aou),
                                  torch.ones_like(sfr), sfr)

        elif func == "lognormal":
            tau, t0 = t[c + "tau"], t[c + "t0"]
            mask = ages < aou
            time_ = torch.where(mask, aou - ages, torch.ones_like(aou - ages))
            sfr = torch.where(mask, (1./torch.sqrt(2.*np.pi*tau**2))*(1./time_)
                              * torch.exp(-(torch.log(time_) - t0)**2
                                          / (2*tau**2)),
                              torch.zeros_like(time_))

        elif func == "dblplaw":
            # 1/((t/tau)**alpha + (t/tau)**-beta), in logs to avoid
            # overflow, relative to its peak (the overall scale does not
            # matter as the SFH is normalised to massformed later). With
            # l = log(t/tau), log(sfr) = -alpha*l - softplus(-(alpha +
            # beta)*l), the same as -logaddexp(alpha*l, -beta*l) but
            # faster. Done in place to avoid passes over memory.
            alpha, beta = t[c + "alpha"], t[c + "beta"]
            mask = ages < aou

            log_t_tau = ((aou - ages).mul_(t[c + "inv_tau"])
                         .clamp_(min=1e-30).log_())
            log_sfr = log_t_tau*(-alpha)
            log_sfr.sub_(torch.nn.functional.softplus(
                log_t_tau.mul_(-(alpha + beta)), threshold=40.))

            # Ages before the Big Bang are excluded from the peak, and set
            # to zero, as are values far below the peak (very small,
            # denormal numbers are slow).
            log_sfr.masked_fill_(~mask, -np.inf)
            log_sfr.sub_(log_sfr.max(dim=1, keepdim=True).values)
            keep = log_sfr > self._log_sfr_min
            sfr = log_sfr.clamp_(min=self._log_sfr_min).exp_().mul_(keep)

        return sfr

    def photometry_scaled(self, theta):
        """ Model photometry in units of flux_unit, as a torch tensor
        (n_models, n_filters), and whether each model is unphysical (a
        torch bool tensor), for a numpy array theta (n_models, ndim). """

        out = self.evaluate_scaled(theta)
        return out["phot"], out["unphysical"]

    def evaluate_scaled(self, theta):
        """ Model outputs for a numpy array theta (n_models, ndim), as a
        dictionary of torch tensors: "phot" (n_models, n_filters) and/or
        "spec" (n_models, n_spec_wavs), in units of flux_unit (or for
        spec_units="mujy", microJanskys/flux_unit), and "unphysical" (a
        bool for each model). """

        with torch.inference_mode():
            out = self._core(self._inputs(np.asarray(theta, dtype=float)))
            out["unphysical"] = out["unphysical"] > 0.
            return out

    def spectrum(self, theta):
        """ Model spectra (n_models, n_spec_wavs) or (n_spec_wavs,) in
        spec_units, as numpy arrays, and whether each model is
        unphysical. """

        theta = np.asarray(theta, dtype=float)
        single = theta.ndim == 1
        out = self.evaluate_scaled(np.atleast_2d(theta))
        spec = out["spec"].cpu().double().numpy()*self.flux_unit
        unphysical = out["unphysical"].cpu().numpy()

        if single:
            return spec[0], unphysical[0]

        return spec, unphysical

    def _inputs(self, theta):
        """ All quantities with one value (or a few) per model, computed
        with numpy in 64-bit precision, then copied to the device in one
        go (each copy to a GPU waits for it to finish its work). """

        n = theta.shape[0]
        mc = self._components(theta)
        b = _upload_batch(n)

        z = mc["redshift"]
        aou = 1e9*np.interp(z, utils.z_array, utils.age_at_z)
        b.add("aou", aou)

        unphysical = np.zeros(n, dtype=bool)

        for comp in self.sfh_comps:
            p = mc[comp]
            unphysical |= self._sfr_inputs(_sfh_func(comp), p, aou, b,
                                           comp + ":")
            b.add(comp + ":mass", 10**p["massformed"])
            b.add(comp + ":zmet_w", _interp_weights(p["metallicity"],
                                                    config.metallicities))

        b.add("unphysical", unphysical.astype(float))

        # Nebular logU interpolation weights
        if self.nebular:
            logU_vals = config.logU
            logU = mc["nebular"]["logU"]
            logU = np.where(logU == logU_vals[0], logU + 1e-10, logU)
            n_logU = logU_vals.shape[0]
            ind = np.clip(np.searchsorted(logU_vals, logU), 1, n_logU - 1)
            w = (logU_vals[ind] - logU)/(logU_vals[ind] - logU_vals[ind-1])

            logU_w = np.zeros((n, n_logU))
            logU_w[np.arange(n), ind] = 1. - w
            logU_w[np.arange(n), ind-1] = w
            b.add("logU_w", logU_w)

        # Dust
        if self.dust:
            d = mc["dust"]
            Av_fact = -np.log(10.)*d["Av"]/2.5
            b.add("Av_fact", Av_fact)

            if self.dust_type == "Salim":
                delta, B = d["delta"], d["B"]
                Rv_m = 4.05/((4.05 + 1)*(4400./5500.)**delta - 4.05)
                b.add("delta", delta)
                b.add("B_Rv", B/Rv_m)

            if "eta" in d:
                b.add("eta_Av_fact", d["eta"]*Av_fact)

            if self._dust_em_fixed is None:
                self._dust_emission_inputs(d, n, b)

        # IGM interpolation (indices as np.interp in bagpipes igm)
        igm_z = self._igm_z
        n_z = igm_z.shape[0]
        ind = np.clip(np.searchsorted(igm_z, z), 0, n_z)
        lo = igm_z[np.clip(ind-1, 0, n_z-1)]
        hi = igm_z[np.clip(ind, 0, n_z-1)]
        with np.errstate(divide="ignore", invalid="ignore"):
            fact = (z - lo)/(hi - lo)

        fact = np.where(ind == 0, 0., fact)
        ind = np.clip(np.where(ind == 0, 1, ind), 1, n_z - 1)
        b.add("igm_fact", fact)
        b.add_int("igm_ind", ind)

        # Luminosity to observed flux, in units of flux_unit
        ldist_cm = 3.086e24*np.interp(z, utils.z_array, utils.ldist_at_z,
                                      left=0., right=0.)
        lum_flux = np.where(z > 0., 4*np.pi*ldist_cm**2, 1.)
        b.add("flux_fact", 3.826e33/(lum_flux*(1. + z))/self.flux_unit)

        # Redshifting as a shift of the wavelength grid (see
        # _filter_photometry)
        if self.has_phot:
            s = np.log1p(z)/self._log_ratio
            shift = np.floor(s + 1e-9).astype(int)
            b.add("frac", (self._ratio**(s - shift) - 1.)/(self._ratio - 1.))
            if self.nebular:
                b.add("fine_shift", np.log1p(z)/self._fine_step)
            b.add_int("shift", shift)
            b.add_int("start", self._pad - self._spec_lo - shift)

        # Spectrum: redshift, and velocity dispersion kernels, as in
        # model_galaxy._calculate_spectrum (each truncated at its own
        # half-width k, and normalised with the trapezium rule), padded
        # with zeros to the largest half-width k_max.
        if self.has_spec:
            b.add("zplus1", 1. + z)

            if self._k_max > 0:
                # A tiny minimum avoids 0/0 for veldisp = 0
                sigma = np.maximum(mc["veldisp"]/self._vres, 1e-6)
                k = 4*(sigma + 1).astype(int)
                if np.any(k > self._k_max):
                    raise ValueError("Bagpipes: veldisp above the prior "
                                     "range.")

                x = np.arange(-self._k_max, self._k_max + 1)
                w = np.exp(-x[None, :]**2/(2*sigma[:, None]**2))
                w *= np.abs(x[None, :]) <= k[:, None]
                ends = np.exp(-k**2/(2*sigma**2))
                w /= (w.sum(axis=1) - ends)[:, None]
                b.add("veldisp_w", w)

        return b.upload(self.device, self.dtype)

    def _core(self, t):
        """ The model photometry and/or spectrum, and unphysical flags,
        from the per-model inputs t (see _inputs), using torch only, as a
        dictionary (see evaluate_scaled). """

        n = t["aou"].shape[0]

        # Star-formation history and chemical enrichment. The SFR of each
        # component is binned into the SSP age bins, and its integral
        # found, in one product, then normalised to massformed.
        sfh_ceh = 0.
        unphysical = t["unphysical"][:, 0]

        for comp in self.sfh_comps:
            c = comp + ":"
            func = _sfh_func(comp)
            sfr = self._sfr(func, t, c, n)
            binned = sfr @ self._binning_norm
            scale = t[c + "mass"][:, 0]/binned[:, -1]
            weights = binned[:, :-1]*scale[:, None]
            sfh_ceh = sfh_ceh + t[c + "zmet_w"][:, :, None]*weights[:, None, :]

            # Star formation before the Big Bang (as a float, > 0 if
            # unphysical). dblplaw and lognormal are zero there already.
            if func not in ["dblplaw", "lognormal"]:
                early = (sfr*(self._ages[None, :] > t["aou"])).amax(dim=1)
                unphysical = torch.maximum(unphysical, early)

        # Stellar emission, split at t_bc into birth clouds and the rest
        # (one product, so the grid is only read once), and the total
        # luminosities (for dust energy balance).
        weights = torch.cat([(sfh_ceh*self._young_mask).reshape(n, -1),
                             (sfh_ceh*self._old_mask).reshape(n, -1)])
        spectra = weights @ self._grid_T
        spectrum_bc, spectrum = spectra[:n], spectra[n:]
        lum = weights[n:] @ self._grid_int + weights[:n] @ self._grid_int_bc

        # Nebular emission from the birth clouds (fesc = 0), with the
        # whole grid weighted in logU in one product.
        if self.nebular:
            neb_w = (sfh_ceh[:, :, :self._neb_index]
                     * self._neb_mask).reshape(n, -1)
            neb_w = (t["logU_w"][:, :, None]*neb_w[:, None, :]).reshape(n, -1)
            spectrum_bc = (spectrum_bc.masked_fill(self._lyc_mask, 0.)
                           + neb_w @ self._neb_grid)
            lum = lum + neb_w @ self._neb_int
            if self.has_phot:
                line_lum = neb_w @ self._line_grid

        # Dust attenuation and energy-balance dust emission, over the
        # whole wavelength axis.
        line_exact = line_pix = None
        if self.dust:
            if self.dust_type == "Calzetti":
                A = self._A_cont[None, :]

            else:
                A = (self._A_calz*torch.exp(t["delta"]*self._log_wavs)
                     + t["B_Rv"]*self._drude)

            if "eta_Av_fact" in t:
                spectrum = (spectrum*torch.exp(t["Av_fact"]*A)
                            + spectrum_bc*torch.exp(t["eta_Av_fact"]*A))

            else:
                spectrum = (spectrum + spectrum_bc)*torch.exp(t["Av_fact"]*A)

            # Birth-cloud attenuation of the emission lines, at their
            # exact wavelengths and at their pixels.
            if self.nebular and self.has_phot:
                if self.dust_type == "Calzetti":
                    A_line = self._A_line[None, :]

                else:
                    A_line = (self._A_line_calz
                              * torch.exp(t["delta"]*self._log_line_wavs)
                              + t["B_Rv"]*self._drude_line)

                bc_fact = (t["eta_Av_fact"] if "eta_Av_fact" in t
                           else t["Av_fact"])
                line_exact = line_lum*torch.exp(bc_fact*A_line)
                line_pix = line_lum*torch.exp(bc_fact*A[:, self._line_ind])

            dust_flux = lum - spectrum @ self._trap_weights
            dust_em = self._dust_emission(t)

        else:
            spectrum = spectrum + spectrum_bc

            if self.nebular and self.has_phot:
                line_exact, line_pix = line_lum, line_lum

        def part(a, b):
            """ The spectrum from pixel a to b, with dust emission. """
            if self.dust:
                return spectrum[:, a:b] + dust_flux[:, None]*dust_em[:, a:b]

            return spectrum[:, a:b]

        def igm(table, n_pix, x):
            """ x with IGM absorption on its first n_pix pixels. """
            if n_pix == 0:
                return x

            ind, fact = t["igm_ind"][:, 0], t["igm_fact"]
            low = table[ind-1]
            trans = low + fact*(table[ind] - low)
            return torch.cat([x[:, :n_pix]*trans, x[:, n_pix:]], dim=1)

        out = {"unphysical": unphysical}

        # Photometry, converted from luminosity to observed flux, in units
        # of flux_unit
        if self.has_phot:
            phot_spec = igm(self._igm_sub, self._igm_n,
                            part(self._spec_lo, self._spec_hi))
            flux, norm = self._filter_photometry(phot_spec, t)

            if self.nebular:
                flux = flux + self._line_photometry_correction(line_exact,
                                                               line_pix, t)

            out["phot"] = flux/norm*t["flux_fact"]

        if self.has_spec:
            spec = igm(self._igm_spec, self._igm_spec_n,
                       part(self._slo, self._shi))
            out["spec"] = self._spectrum_output(spec, t)

        return out

    def _spectrum_output(self, spec, t):
        """ The observed spectrum (n_models, n_spec_wavs) in units of
        flux_unit, from the rest-frame spectrum (in luminosity) from pixel
        slo to shi, as model_galaxy._calculate_spectrum. """

        n = spec.shape[0]

        # Velocity dispersion: a convolution with each model's kernel
        if self._k_max > 0:
            spec = torch.nn.functional.conv1d(spec[None],
                                              t["veldisp_w"][:, None, :],
                                              groups=n)[0]

        # Redshifting and resampling onto the new bins (as SpectRes): the
        # integral of the spectrum up to each new bin edge, from the
        # cumulative sum over the old bins, in rest-frame wavelengths.
        # In 64-bit (except on Apple GPUs), as the differences between
        # cumulative sums lose precision.
        x = spec.to(self._rebin_dtype)
        scale = t["zplus1"].to(self._rebin_dtype)
        edges = self._old_edges
        m = x.shape[1]

        cum = torch.cat([torch.zeros((n, 1), dtype=x.dtype,
                                     device=self.device),
                         torch.cumsum(x*self._old_widths, dim=1)], dim=1)
        q = self._new_edges[None, :]/scale
        j = (torch.searchsorted(edges, q, right=True) - 1).clamp_(0, m - 1)
        integral = cum.gather(1, j) + x.gather(1, j)*(q - edges[j])

        new = (scale*(integral[:, 1:] - integral[:, :-1])
               / torch.diff(self._new_edges))
        inside = (q[:, :-1] >= edges[0]) & (q[:, 1:] <= edges[-1])
        new = (new*inside).to(self.dtype)

        # Fixed broadening on the resolution curve grid, then resampling
        # onto the observed wavelengths.
        if self._r_kernel is not None:
            new = torch.nn.functional.conv1d(new[:, None, :],
                                             self._r_kernel)[:, 0]
            inds, weights = self._final_rebin
            new = (new[:, inds]*weights).sum(dim=2)

        new = new*t["flux_fact"]

        if self.spec_units == "mujy":
            new = new*self._mujy

        return new

    def _line_photometry_correction(self, line_exact, line_pix, t):
        """ Change to the filter-integrated flux from calculating the
        emission line fluxes exactly, given the line luminosities with
        dust attenuation at their exact wavelengths and at their pixels
        (see _setup_line_photometry). """

        ind, fact = t["igm_ind"][:, 0], t["igm_fact"]

        def igm(table):
            low = table[ind-1]
            return low + fact*(table[ind] - low)

        line_exact = line_exact*igm(self._igm_line)
        line_pix = line_pix*igm(self._igm_line_pix)

        # The correction is a weighted sum of filter transmission rows:
        # from the fine filter table at the exact observed wavelengths
        # (added), and from the model's filter array at the lines' pixels
        # (subtracted), each interpolated between two rows. It is done in
        # one weighted sum over rows of a combined table (embedding_bag),
        # avoiding large intermediate arrays.
        n_fine = self._fine_filt.shape[0]
        n_wav = self._filt_array.shape[0]
        zero_row = n_fine + n_wav

        # Exact observed wavelengths, as positions in the fine table
        pos = self._line_fine_pos[None, :] + t["fine_shift"]
        i = pos.floor().long().clamp_(0, n_fine - 2)
        f = pos - i

        # The lines' pixels, as rows of the filter array (see
        # _filter_photometry), or the zero row beyond its end.
        row = self._line_ind[None, :] + t["shift"]
        row_low = torch.where(row <= n_wav - 1, row + n_fine, zero_row)
        row_high = torch.where(row + 1 <= n_wav - 1, row + 1 + n_fine,
                               zero_row)
        frac = t["frac"]

        w_exact = line_exact*self._line_wavs
        w_pix = line_pix*self._line_pix_weight

        index = torch.cat([i, i + 1, row_low, row_high], dim=1)
        weights = torch.cat([w_exact*(1. - f), w_exact*f,
                             -w_pix*(1. - frac), -w_pix*frac], dim=1)

        return torch.nn.functional.embedding_bag(index, self._line_table,
                                                 per_sample_weights=weights,
                                                 mode="sum")

    def _dust_emission_inputs(self, d, n, b):
        """ Per-model interpolation indices and weights for the dust
        emission grids. """

        def values(key, default):
            return np.broadcast_to(d.get(key, default), (n,))

        qpah, umin = values("qpah", 2.), values("umin", 1.)
        qi = np.searchsorted(self._qpah_vals, qpah)
        ui = np.searchsorted(self._umin_vals, umin)
        b.add("gamma", values("gamma", 0.01))
        b.add("qf", (qpah - self._qpah_vals[qi-1])
              / (self._qpah_vals[qi] - self._qpah_vals[qi-1]))
        b.add("uf", (umin - self._umin_vals[ui-1])
              / (self._umin_vals[ui] - self._umin_vals[ui-1]))
        b.add_int("qi", qi)
        b.add_int("ui", ui)

    def _dust_emission(self, t):
        """ Normalised dust emission spectrum, as bagpipes dust_emission,
        on the whole wavelength axis, (1, n) if fixed, otherwise
        (n_models, n). """

        if self._dust_em_fixed is not None:
            return self._dust_em_fixed[None, :]

        qi, ui = t["qi"][:, 0], t["ui"][:, 0]
        qf, uf, gamma = t["qf"], t["uf"], t["gamma"]

        def interp(grids):
            lo = qf*grids[qi+1, ui] + (1 - qf)*grids[qi, ui]
            hi = qf*grids[qi+1, ui+1] + (1 - qf)*grids[qi, ui+1]
            return (1 - uf)*lo + uf*hi

        model = (gamma*interp(self._dust_umax)
                 + (1 - gamma)*interp(self._dust_only))
        return model/(model @ self._trap_weights)[:, None]

    def _filter_photometry(self, spectrum, t):
        """ Photometry through the filters, for the rest-frame spectrum
        (in luminosity) from spec_lo to spec_hi. Gives the same result as
        bagpipes filter_set, which interpolates the filter curves at the
        redshifted wavelengths. With the constant pixel ratio (see
        _setup_uniform_filters), rest-frame pixel j lands between
        observed pixels j + shift and j + shift + 1 with the same
        fraction for all j, so the integration weights can be shifted
        onto the observed pixels, then multiplied by the fixed filter
        curves. """

        n_models = spectrum.shape[0]
        frac = t["frac"]
        x = spectrum*self._weights_sub

        if self._pad > 0:
            x = torch.cat([torch.zeros((n_models, self._pad),
                                       device=self.device, dtype=self.dtype),
                           x], dim=1)

        low_ind = t["start"] + self._obs_inds[None, :]
        low = torch.gather(x, 1, low_ind) @ self._filt_sub
        high = torch.gather(x, 1, low_ind - 1) @ self._filt_sub

        shift = t["shift"][:, 0]
        norm = (1. - frac)*self._norm_low[shift] + frac*self._norm_high[shift]

        return (1. - frac)*low + frac*high, norm


def _make_bins(wavs):
    """ Bin edges for pixel centres wavs, as SpectRes make_bins. """

    edges = np.zeros(wavs.shape[0] + 1)
    edges[0] = wavs[0] - (wavs[1] - wavs[0])/2
    edges[-1] = wavs[-1] + (wavs[-1] - wavs[-2])/2
    edges[1:-1] = (wavs[1:] + wavs[:-1])/2

    return edges


class _upload_batch(object):
    """ Per-model numpy arrays, gathered so they can be copied to the
    device in one go. Each is stored as (n_models, k) columns of one
    float array or one integer array. """

    def __init__(self, n):
        self.n = n
        self.floats, self.ints = [], []

    def add(self, name, x):
        x = np.broadcast_to(np.asarray(x, dtype=float),
                            (self.n,) + np.shape(x)[1:])
        self.floats.append((name, x.reshape(self.n, -1)))

    def add_int(self, name, x):
        x = np.broadcast_to(np.asarray(x, dtype=np.int64),
                            (self.n,) + np.shape(x)[1:])
        self.ints.append((name, x.reshape(self.n, -1)))

    def upload(self, device, dtype):
        out = {}
        for arrays, dt in [(self.floats, dtype), (self.ints, torch.long)]:
            if len(arrays) == 0:
                continue

            data = np.concatenate([a for _, a in arrays], axis=1)
            data = torch.as_tensor(data, dtype=dt).to(device,
                                                      non_blocking=True)

            i = 0
            for name, a in arrays:
                out[name] = data[:, i:i + a.shape[1]]
                i += a.shape[1]

        return out
