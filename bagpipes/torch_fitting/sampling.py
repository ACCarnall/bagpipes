from __future__ import print_function, division, absolute_import

import time
import numpy as np
import torch

from scipy.special import erf, erfinv

from .. import utils
from .model import photometric_model, _sfh_func


def _prior_transform(pdf, u, limits, hyper):
    """ Vectorised bagpipes prior transforms (fitting/prior.py), mapping
    u in (0, 1) to parameter values. """

    lo, hi = limits

    if pdf == "uniform":
        return lo + (hi - lo)*u

    if pdf == "log_10":
        return 10**(np.log10(hi/lo)*u + np.log10(lo))

    if pdf == "log_e":
        return np.exp(np.log(hi/lo)*u + np.log(lo))

    if pdf == "pow_10":
        return np.log10((10**hi - 10**lo)*u + 10**lo)

    if pdf == "recip":
        return 1./((1./hi - 1./lo)*u + 1./lo)

    if pdf == "recipsq":
        return 1./np.sqrt((1./hi**2 - 1./lo**2)*u + 1./lo**2)

    if pdf == "exponential":
        return -hyper["scale"]*np.log1p(-u)

    if pdf == "Gaussian":
        mu, sigma = hyper["mu"], hyper["sigma"]
        u_max = erf((hi - mu)/np.sqrt(2)/sigma)
        u_min = erf((lo - mu)/np.sqrt(2)/sigma)
        return sigma*np.sqrt(2)*erfinv((u_max - u_min)*u + u_min) + mu

    raise NotImplementedError("Bagpipes: " + pdf + " priors are not "
                              "supported for PyTorch fitting.")


def _prior_cdf(pdf, x, limits):
    """ Prior cumulative probability at x, for the priors on dblplaw tau
    which can be truncated at the age of the Universe. """

    lo, hi = limits

    if pdf == "uniform":
        return (x - lo)/(hi - lo)

    if pdf == "log_10" or pdf == "log_e":
        return np.log(x/lo)/np.log(hi/lo)

    raise NotImplementedError(pdf)


class torch_posterior(object):
    """ The posterior for a bagpipes fit to photometry and/or a spectrum,
    evaluated with the PyTorch model in photometric_model.

    The sampler works in the unit cube u, which transform() maps to
    parameter values with bagpipes' prior transforms, so the prior is
    exactly the bagpipes prior.

    Bagpipes rejects unphysical models (zero likelihood). For dblplaw,
    whose tau must not exceed 1.5 times the age of the Universe at the
    model's redshift, tau is instead drawn from its prior truncated at
    that limit, with a weight equal to the fraction of the prior kept.
    This gives exactly the same posterior as bagpipes, without a hard
    boundary in parameter space.

    The spectroscopic likelihood is as bagpipes fitted_model._lnlike_spec,
    with optional calibration ("calib", types polynomial_bayesian and
    polynomial_max_like) and noise ("noise", type white_scaled) models.
    Covariance matrices and Gaussian process noise are not supported.

    Parameters
    ----------

    galaxy : bagpipes.galaxy
        The galaxy to fit (photometry and/or a spectrum, with
        out_units="ergscma").

    fit_instructions : dict
        Bagpipes fit_instructions, within the scope of photometric_model.

    device, dtype : optional
        Where and in what precision to evaluate the model, see
        photometric_model.
    """

    def __init__(self, galaxy, fit_instructions, device=None, dtype=None):

        filt_list = galaxy.filt_list if galaxy.photometry_exists else None
        spec_wavs = galaxy.spec_wavs if galaxy.spectrum_exists else None

        self.model = photometric_model(fit_instructions, filt_list=filt_list,
                                       spec_wavs=spec_wavs, device=device,
                                       dtype=dtype)
        self.params = self.model.params
        self.ndim = self.model.ndim

        # Where the calibration and noise parameters come from: indices in
        # the parameter vector, or fixed values.
        fi = self.model.fit_instructions
        self._calib = fi.get("calib")
        self._noise = fi.get("noise")

        def source(comp, key):
            name = comp + ":" + key
            if name in self.params:
                return self.params.index(name)

            return float(fi[comp][key])

        if (self._calib is not None
                and self._calib["type"] == "polynomial_bayesian"):
            n_coef = 0
            while str(n_coef) in self._calib:
                n_coef += 1
            self._calib_src = [source("calib", str(k)) for k in range(n_coef)]

        if self._noise is not None:
            self._noise_src = source("noise", "scaling")

        self.set_data(galaxy)

        # dblplaw tau parameters to truncate at 1.5 x age of the Universe
        self._tau_inds = []
        for comp in self.model.sfh_comps:
            name = comp + ":tau"
            if _sfh_func(comp) == "dblplaw" and name in self.params:
                i = self.params.index(name)
                if self.model.pdfs[i] in ["uniform", "log_10", "log_e"]:
                    self._tau_inds.append(i)

        self._z_ind = None
        self._z_fixed = None
        if "redshift" in self.params:
            self._z_ind = self.params.index("redshift")

        else:
            self._z_fixed = float(fi["redshift"])

    def set_data(self, galaxy):
        """ Set the galaxy to fit. This can be changed between fits of
        objects with the same filters and spectral wavelengths, without
        setting up the model again (e.g. to fit a catalogue). """

        if galaxy.out_units != "ergscma":
            raise ValueError("Bagpipes: PyTorch fitting needs "
                             "out_units='ergscma'.")

        if (galaxy.photometry_exists != self.model.has_phot
                or galaxy.spectrum_exists != self.model.has_spec):
            raise ValueError("Bagpipes: the galaxy's data differ from those "
                             "the model was set up for.")

        if galaxy.index_list is not None or galaxy.line_labels is not None:
            raise NotImplementedError("Bagpipes: fitting spectral indices or "
                                      "line fluxes is not supported.")

        if self.model.has_phot and ([str(f) for f in galaxy.filt_list]
                                    != [str(f) for f in self.model.filt_list]):
            raise ValueError("Bagpipes: the galaxy's filt_list differs from "
                             "the one the model was set up with.")

        if self.model.has_spec:
            if getattr(galaxy, "spec_cov", None) is not None:
                raise NotImplementedError("Bagpipes: spectral covariance "
                                          "matrices are not supported.")

            if not np.array_equal(galaxy.spec_wavs, self.model.spec_wavs):
                raise ValueError("Bagpipes: the galaxy's spectral wavelengths "
                                 "differ from those the model was set up "
                                 "with.")

        self.galaxy = galaxy
        self._obs, self._ivar, self.K_phot = self._data(galaxy)

        if self.model.has_spec:
            self._setup_spec_data(galaxy)

    def _data(self, galaxy):
        """ Observed fluxes and inverse variances (in the model's flux
        unit, as tensors) and the constant term of the bagpipes
        photometric log-likelihood, for a galaxy (None, None and zero
        without photometry). """

        if not galaxy.photometry_exists:
            return None, None, 0.

        unit = self.model.flux_unit
        obs = self.model._tensor(galaxy.photometry[:, 1]/unit)
        ivar = self.model._tensor(1./(galaxy.photometry[:, 2]/unit)**2)
        K_phot = -0.5*np.sum(np.log(2*np.pi*galaxy.photometry[:, 2]**2))

        return obs, ivar, K_phot

    def _setup_spec_data(self, galaxy):
        """ The observed spectrum and its errors (in the model's flux
        unit), and the Chebyshev polynomials for the calibration model, at
        x, the wavelengths mapped onto (-1, 1) as in bagpipes calib_model. """

        m = self.model
        spectrum = galaxy.spectrum
        unit = m.flux_unit
        self._spec_y = m._tensor(spectrum[:, 1]/unit)
        self._spec_err = m._tensor(spectrum[:, 2]/unit)
        self._spec_ivar = 1./self._spec_err**2

        # Masked pixels don't contribute to the noise normalisation
        self._n_good = int(np.sum(spectrum[:, 2] < 10**50.))

        if self._calib is None:
            return

        w = spectrum[:, 0]
        x = 2.*(w - (w[0] + (w[-1] - w[0])/2.))/(w[-1] - w[0])

        if self._calib["type"] == "polynomial_bayesian":
            n_coef = len(self._calib_src)

        else:
            n_coef = int(self._calib["order"]) + 1

        self._cheb = m._tensor(
            np.polynomial.chebyshev.chebvander(x, n_coef - 1).T)

        if self._calib["type"] == "polynomial_max_like":
            y, y_err = spectrum[:, 1], spectrum[:, 2]
            self._ml_mask = m._tensor(y == 0., torch.bool)
            self._ml_y = m._tensor(np.where(y == 0., 1., y)/unit)
            self._ml_yerr = m._tensor(y_err/unit)

    def _per_model(self, theta, src):
        """ Values (n_points, 1) from the parameter vector or a fixed
        value. """

        if isinstance(src, int):
            vals = theta[:, src]

        else:
            vals = np.full(theta.shape[0], src)

        return self.model._tensor(vals[:, None])

    def _lnlike_spec(self, spec, theta):
        """ Spectroscopic log-likelihoods (as a tensor) for model spectra
        spec (n_points, n_wavs), as bagpipes fitted_model._lnlike_spec. """

        y, ivar = self._spec_y, self._spec_ivar

        if self._calib is not None:
            if self._calib["type"] == "polynomial_bayesian":
                coefs = torch.cat([self._per_model(theta, s)
                                   for s in self._calib_src], dim=1)

            else:
                coefs = self._max_like_calib(spec)

            spec = spec/(coefs @ self._cheb)

        lnlike = 0.
        if self._noise is not None:
            scaling = self._per_model(theta, self._noise_src)
            ivar = ivar/scaling**2
            lnlike = -self._n_good*torch.log(scaling[:, 0])

        chisq = ((y - spec)**2*ivar).sum(dim=1)

        return lnlike - 0.5*chisq

    def _max_like_calib(self, spec):
        """ Coefficients of the maximum-likelihood calibration polynomial
        for each model, as bagpipes calib_model.polynomial_max_like (a
        weighted least squares fit of model/data). """

        dt = (torch.float32 if self.model.device.type == "mps"
              else torch.float64)
        y = self._ml_y.to(dt)
        model = spec.to(dt)
        ratio = (model/y).masked_fill(self._ml_mask, 0.)
        errs = (self._ml_yerr.to(dt)*model/y**2).abs()
        w = (1./errs).masked_fill(self._ml_mask, 0.)

        # Weighted least squares, as numpy chebfit: the columns of the
        # weighted design matrix are scaled to unit length first, for
        # numerical stability.
        A = w[:, :, None]*self._cheb.to(dt).T[None, :, :]
        scale = torch.linalg.vector_norm(A, dim=1, keepdim=True)
        scale = torch.where(scale > 0., scale, torch.ones_like(scale))
        sol = torch.linalg.lstsq(A/scale, (w*ratio)[:, :, None]).solution

        return (sol[:, :, 0]/scale[:, 0, :]).to(self.model.dtype)

    def transform(self, u):
        """ Parameter values for points u (n_points, ndim) in the unit
        cube, and the log of the prior weight from truncating dblplaw
        tau. """

        m = self.model
        theta = np.empty_like(u)
        for i in range(self.ndim):
            theta[:, i] = _prior_transform(m.pdfs[i], u[:, i], m.limits[i],
                                           m.hyper_params[i])

        log_w = np.zeros(u.shape[0])
        if len(self._tau_inds) > 0:
            if self._z_ind is not None:
                z = theta[:, self._z_ind]

            else:
                z = self._z_fixed

            age = np.interp(z, utils.z_array, utils.age_at_z)

            for i in self._tau_inds:
                lo, hi = m.limits[i]
                upper = np.minimum(hi, 1.5*age)
                frac = _prior_cdf(m.pdfs[i], upper, (lo, hi))
                frac_c = np.clip(frac, 1e-300, 1.)
                theta[:, i] = _prior_transform(m.pdfs[i], u[:, i]*frac_c,
                                               m.limits[i], m.hyper_params[i])
                log_w = log_w + np.where(frac > 0., np.log(frac_c), -np.inf)

        return theta, log_w

    def lnlike(self, theta, obs=None, ivar=None):
        """ Log-likelihoods (up to K_phot) for parameter vectors theta
        (n_points, ndim), -inf for unphysical models. For photometry, obs
        and ivar default to the galaxy set by set_data, and can also be
        given per point, as (n_points, n_filters) tensors. """

        out = self.model.evaluate_scaled(theta)

        with torch.inference_mode():
            lnlike = 0.

            if self.model.has_phot:
                obs = self._obs if obs is None else obs
                ivar = self._ivar if ivar is None else ivar
                lnlike = lnlike - 0.5*((obs - out["phot"])**2*ivar).sum(dim=1)

            if self.model.has_spec:
                lnlike = lnlike + self._lnlike_spec(out["spec"], theta)

        lnlike = lnlike.cpu().double().numpy()
        bad = out["unphysical"].cpu().numpy() | ~np.isfinite(lnlike)

        return np.where(bad, -np.inf, lnlike)


def _systematic_resample(weights, rng):
    """ Indices from systematic resampling with normalised weights. """

    n = weights.shape[0]
    positions = (rng.random() + np.arange(n))/n
    return np.minimum(np.searchsorted(np.cumsum(weights), positions), n - 1)


class pocomc_fit(torch_posterior):
    """ Fit with pocoMC (Karamanis et al.) using the batched PyTorch
    model. See torch_posterior for how the prior is handled. """

    def run(self, n_effective=2048, n_active=None, sample="rwm",
            precondition=False, n_total=1024, seed=0, verbose=True,
            **sampler_kwargs):
        """ Fit with pocoMC (Karamanis et al.), using the same batched
        PyTorch likelihood. By default this runs pocoMC as a plain
        tempered SMC sampler (no normalising flow) with random-walk
        moves, which tested as reliable for objects with several modes
        (e.g. in redshift). pocoMC must be installed (pip install
        pocomc).

        Parameters
        ----------

        n_effective : int - optional
            pocoMC's effective number of particles. In tests on UDS
            photometry, objects whose redshift posterior missed the
            right mode fell from 7.3% with 512 to 1.9% with 2048.

        n_active : int - optional
            Number of particles moved at each step, n_effective/2 by
            default.

        sample : string - optional
            pocoMC's MCMC move, "rwm" (random-walk Metropolis) or "tpcn".

        precondition : bool - optional
            Whether pocoMC trains a normalising flow to precondition the
            moves. This is more robust but much slower.

        n_total : int - optional
            Effective number of posterior samples pocoMC collects at the
            end of the run (also used for the evidence). bagpipes.fit
            sets this to max(1024, 2*n_posterior), so the n_posterior
            samples it draws are effectively independent. In tests with
            the default n_posterior of 500, results matched pocoMC's
            default of 4096, with fits 35-60% faster.

        sampler_kwargs : optional
            Further options passed to pocomc.Sampler, e.g. n_steps (the
            minimum number of MCMC steps per temperature) or metric.

        Returns a dictionary with the equally weighted posterior samples
        (samples2d), their log-likelihoods (lnlike), the log-evidence and
        its uncertainty (lnz, lnz_err), the number of likelihood
        evaluations (n_evals), the number of unique samples (n_unique),
        the runtime and the parameter names (params).
        """

        import pocomc
        from scipy.stats import uniform

        time0 = time.time()
        d = self.ndim
        n_evals = [0]

        def loglike(u):
            u = np.atleast_2d(u)
            n_evals[0] += u.shape[0]
            theta, log_w = self.transform(u)
            lnl = self.lnlike(theta) + log_w
            return np.where(np.isfinite(lnl), lnl, -1e300)

        if n_active is None:
            n_active = n_effective//2

        sampler = pocomc.Sampler(pocomc.Prior([uniform(0, 1)]*d), loglike,
                                 vectorize=True, n_effective=n_effective,
                                 n_active=n_active, sample=sample,
                                 precondition=precondition,
                                 random_state=seed, **sampler_kwargs)

        sampler.run(n_total=n_total, n_evidence=n_total, progress=verbose)

        u, weights, _, _ = sampler.posterior()
        log_z, log_z_err = sampler.evidence()

        # Equally weighted posterior samples.
        rng = np.random.default_rng(seed)
        ind = _systematic_resample(weights/np.sum(weights), rng)
        u = u[ind]
        theta, _ = self.transform(u)
        lnl = self.lnlike(theta)

        runtime = time.time() - time0

        results = {"samples2d": theta,
                   "lnlike": lnl + self.K_phot,
                   "lnz": log_z + self.K_phot,
                   "lnz_err": (np.nan if log_z_err is None
                               else float(log_z_err)),
                   "n_evals": n_evals[0],
                   "n_unique": len(np.unique(u, axis=0)),
                   "runtime": runtime,
                   "params": self.params}

        if verbose:
            print("\nBagpipes: pocoMC finished in " + "{:.1f}".format(runtime)
                  + " s, " + str(n_evals[0]) + " likelihood evaluations, "
                  + "lnZ = " + "{:.2f}".format(results["lnz"]) + ".\n")

        return results
