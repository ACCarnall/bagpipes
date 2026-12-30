from __future__ import print_function, division, absolute_import

import numpy as np
import time

from copy import deepcopy

from .prior import prior, dirichlet
from .calibration import calib_model
from .noise import noise_model
from ..models.model_galaxy import model_galaxy


class fitted_model(object):
    """ Contains a model which is to be fitted to observational data.

    Parameters
    ----------

    galaxy : bagpipes.galaxy
        A galaxy object containing the photomeric and/or spectroscopic
        data you wish to fit.

    fit_instructions : dict
        A dictionary containing instructions on the kind of model which
        should be fitted to the data.

    time_calls : bool - optional
        Whether to print information on the average time taken for
        likelihood calls.
    """

    def __init__(self, gal_list, fit_instructions, time_calls=False):

        self.gal_list = gal_list
        self.fit_instructions = deepcopy(fit_instructions)
        self.model_components = deepcopy(fit_instructions)
        self.time_calls = time_calls

        # assign orider to the galaxy objects
        for i,gal in enumerate(self.gal_list):
            gal.order = i+1
            # precompute some if statements for lnlike speedup
            gal.r_curve_key = f"R_curve{gal.order}"
            gal.calib_key = f"calib{gal.order}"
            gal.noise_key = f"noise{gal.order}"
            gal.has_r_curve = gal.r_curve_key in self.fit_instructions
            gal.has_calib = gal.calib_key in self.fit_instructions
            gal.has_noise = gal.noise_key in self.fit_instructions

        self._set_constants()
        self._process_fit_instructions()

        self.prior = prior(self.limits, self.pdfs, self.hyper_params)
        self.model_gal_list = None

        # create a shared sfh object stored here to avoid repeating sfh calculations
        self.shared_sfh = None

        if self.time_calls:
            self.times = np.zeros(1000)
            self.n_calls = 0

    def _process_fit_instructions(self):
        all_keys = []           # All keys in fit_instructions and subs
        all_vals = []           # All vals in fit_instructions and subs

        self.params = []        # Parameters to be fitted
        self.limits = []        # Limits for fitted parameter values
        self.pdfs = []          # Probability densities within lims
        self.hyper_params = []  # Hyperparameters of prior distributions
        self.mirror_pars = {}   # Params which mirror a fitted param

        # Flatten the input fit_instructions dictionary.
        for key in list(self.fit_instructions):
            if not isinstance(self.fit_instructions[key], dict):
                all_keys.append(key)
                all_vals.append(self.fit_instructions[key])

            else:
                for sub_key in list(self.fit_instructions[key]):
                    all_keys.append(key + ":" + sub_key)
                    all_vals.append(self.fit_instructions[key][sub_key])

        # Sort the resulting lists alphabetically by parameter name.
        indices = np.argsort(all_keys)
        all_vals = [all_vals[i] for i in indices]
        all_keys.sort()

        # Find parameters to be fitted and extract their priors.
        for i in range(len(all_vals)):
            # R_curve cannot be fitted and is either unset or must be a 2D numpy array
            if not all_keys[i] == 'R_curve':
                if isinstance(all_vals[i], tuple):
                    self.params.append(all_keys[i])
                    self.limits.append(all_vals[i])  # Limits on prior.

                    # Prior probability densities between these limits.
                    prior_key = all_keys[i] + "_prior"
                    if prior_key in list(all_keys):
                        self.pdfs.append(all_vals[all_keys.index(prior_key)])

                    else:
                        self.pdfs.append("uniform")

                    # Any hyper-parameters of these prior distributions.
                    self.hyper_params.append({})
                    for i in range(len(all_keys)):
                        if all_keys[i].startswith(prior_key + "_"):
                            hyp_key = all_keys[i][len(prior_key)+1:]
                            self.hyper_params[-1][hyp_key] = all_vals[i]

                # Find any parameters which mirror the value of a fit param.
                if all_vals[i] in all_keys:
                    self.mirror_pars[all_keys[i]] = all_vals[i]

                if all_vals[i] == "dirichlet":
                    n = all_vals[all_keys.index(all_keys[i][:-6])]
                    comp = all_keys[i].split(":")[0]
                    for j in range(1, n):
                        self.params.append(comp + ":dirichletr" + str(j))
                        self.pdfs.append("uniform")
                        self.limits.append((0., 1.))
                        self.hyper_params.append({})

        # Find the dimensionality of the fit
        self.ndim = len(self.params)

    def _set_constants(self):
        """ Calculate constant factors used in the lnlike function. """

        for gal in self.gal_list:
            if gal.photometry_exists:
                log_error_factors = np.log(2*np.pi*gal.photometry[:, 2]**2)
                gal.K_phot = -0.5*np.sum(log_error_factors)
                gal.inv_sigma_sq_phot = 1./gal.photometry[:, 2]**2
        
            if gal.line_labels is not None:
                log_error_factors = np.log(2*np.pi*gal.line_fluxes[:, 1]**2)
                gal.K_lines = -0.5*np.sum(log_error_factors)
                gal.inv_sigma_sq_lines = 1./gal.line_fluxes[:, 1]**2
        
            if gal.index_list is not None:
                log_error_factors = np.log(2*np.pi*gal.indices[:, 1]**2)
                gal.K_ind = -0.5*np.sum(log_error_factors)
                gal.inv_sigma_sq_ind = 1./gal.indices[:, 1]**2

    def lnlike(self, x, ndim=0, nparam=0):
        """ Returns the log-likelihood for a given parameter vector. """

        if self.time_calls:
            time0 = time.time()

            if self.n_calls == 0:
                self.wall_time0 = time.time()

        # Update the model_galaxy with the parameters from the sampler.
        self._update_model_components(x)

        if self.shared_sfh is None:
        self.shared_sfh = star_formation_history(self.model_components)

        # check if SFH is older than the universe, if yes, return zero
        self.shared_sfh.update(self.model_components)
        if self.shared_sfh.unphysical:
            return -9.99*10**99

        if self.model_gal_list is None:
            # build a model galaxy for each instance in self.gal_list
            self.model_gal_list = []
            for gal in self.gal_list:
                if gal.has_r_curve:
                    # adjust R_curve key
                    model_comp = self.model_components.copy()
                    model_comp['R_curve'] = model_comp.pop(gal.r_curve_key)
                else:
                    model_comp = self.model_components
                self.model_gal_list.append(
                    model_galaxy(
                        model_comp,
                        filt_list = gal.filt_list,
                        spec_wavs = gal.spec_wavs,
                        index_list = gal.index_list,
                        spec_units = gal.out_units,
                        phot_units = gal.out_units
                    )
                )

        for gal,model_gal in zip(self.gal_list, self.model_gal_list):
            if gal.has_r_curve:
                # adjust R_curve key
                model_comp = self.model_components.copy()
                model_comp['R_curve'] = model_comp.pop(gal.r_curve_key)
            else:
                model_comp = self.model_components

            # replace model sfh with shared_sfh
            model_gal.sfh = self.shared_sfh
            # only need to update observables
            model_gal.model_comp = model_comp
            model_gal.update_observables(model_comp)

        lnlike = 0.

        # loop through each instance in self.gal_list and sum the lnlike
        for gal,model_gal in zip(self.gal_list, self.model_gal_list):

            if gal.spectrum_exists and gal.index_list is None:
                lnlike += self._lnlike_spec(gal, model_gal)
        
            if gal.photometry_exists:
                lnlike += self._lnlike_phot(gal, model_gal)
        
            if gal.line_labels is not None:
                lnlike += self._lnlike_line_fluxes(gal, model_gal)
        
            if gal.index_list is not None:
                lnlike += self._lnlike_indices(gal, model_gal)

        # Return zero likelihood if lnlike = nan (something went wrong).
        if np.isnan(lnlike):
            print("Bagpipes: lnlike was nan, replaced with zero probability.")
            return -9.99*10**99

        if not np.isfinite(lnlike):
            print("Bagpipes: lnlike was infinite, replaced with zero probability.")
            return -9.99*10**99

        # Functionality for timing likelihood calls.
        if self.time_calls:
            self.times[self.n_calls] = time.time() - time0
            self.n_calls += 1

            if self.n_calls == 1000:
                self.n_calls = 0
                print("Mean likelihood call time:", np.round(np.mean(self.times), 4))
                print("Wall time per lnlike call:", np.round((time.time() - self.wall_time0)/1000., 4))

        return lnlike

    def _lnlike_phot(self, gal, model_gal):
        """ Calculates the log-likelihood for photometric data. """

        diff = (gal.photometry[:, 1] - model_gal.photometry)**2
        chisq_phot = np.sum(diff*gal.inv_sigma_sq_phot)

        return gal.K_phot - 0.5*chisq_phot

    def _lnlike_spec(self, gal, model_gal):
        """ Calculates the log-likelihood for spectroscopic data. This
        includes options for fitting flexible spectral calibration and
        covariant noise models. """

        # Optionally divide the model by a polynomial for calibration.
        if gal.has_calib:
            gal.calib = calib_model(self.model_components[gal.calib_key],
                                    gal.spectrum,
                                    model_gal.spectrum)

            model = model_gal.spectrum[:, 1]/gal.calib.model

        else:
            model = model_gal.spectrum[:, 1]

        # Calculate differences between model and observed spectrum
        diff = (gal.spectrum[:, 1] - model)

        if gal.has_noise:
            if gal.spec_cov is not None:
                raise ValueError("Noise modelling is not currently supported "
                                "with manually specified covariance matrix.")

            gal.noise = noise_model(self.model_components[gal.noise_key],
                                    gal, model)
        else:
            gal.noise = noise_model({}, gal, model)

        #
        if gal.noise.corellated:
            lnlike_spec = gal.noise.gp.lnlikelihood(gal.noise.diff)

            return lnlike_spec

        else:
            # Allow for calculation of chi-squared with direct input
            # covariance matrix - experimental!
            if gal.spec_cov is not None:
                diff_cov = np.dot(diff.T, gal.spec_cov_inv)
                chisq_spec = np.dot(diff_cov, diff)

                return -0.5*chisq_spec

            chisq_spec = np.sum(gal.noise.inv_var*diff**2)

            if gal.has_noise:
                c_spec = -np.log(self.model_components[gal.noise_key]["scaling"])
                K_spec = gal.spectrum.shape[0]*c_spec

            else:
                K_spec = 0.

            return K_spec - 0.5*chisq_spec

    def _lnlike_line_fluxes(self, gal, model_gal):
        """ Calculates the log-likelihood for spectral indices. """

        labels = gal.line_labels
        model_line_fluxes = [model_gal.line_fluxes[l] for l in labels]
        model_line_fluxes = np.array(model_line_fluxes)

        diff = (gal.line_fluxes[:, 0] - model_line_fluxes)**2
        chisq_lines = np.sum(diff*gal.inv_sigma_sq_lines)

        return gal.K_lines - 0.5*chisq_lines

    def _lnlike_indices(self, gal, model_gal):
        """ Calculates the log-likelihood for spectral indices. """

        diff = (gal.indices[:, 0] - model_gal.indices)**2
        chisq_ind = np.sum(diff*gal.inv_sigma_sq_ind)

        return gal.K_ind - 0.5*chisq_ind

    def _update_model_components(self, param):
        """ Generates a model object with the current parameters. """

        dirichlet_comps = []

        # Substitute values of fit params from param into model_comp.
        for i in range(len(self.params)):
            split = self.params[i].split(":")
            if len(split) == 1:
                self.model_components[self.params[i]] = param[i]

            elif len(split) == 2:
                if "dirichlet" in split[1]:
                    if split[0] not in dirichlet_comps:
                        dirichlet_comps.append(split[0])

                else:
                    self.model_components[split[0]][split[1]] = param[i]

        # Set any mirror params to the value of the relevant fit param.
        for key in list(self.mirror_pars):
            split_par = key.split(":")
            split_val = self.mirror_pars[key].split(":")
            fit_val = self.model_components[split_val[0]][split_val[1]]
            self.model_components[split_par[0]][split_par[1]] = fit_val

        # Deal with any Dirichlet distributed parameters.
        if len(dirichlet_comps) > 0:
            comp = dirichlet_comps[0]
            n_bins = 0
            for i in range(len(self.params)):
                split = self.params[i].split(":")
                if (split[0] == comp) and ("dirichlet" in split[1]):
                    n_bins += 1

            self.model_components[comp]["r"] = np.zeros(n_bins)

            j = 0
            for i in range(len(self.params)):
                split = self.params[i].split(":")
                if (split[0] == comp) and "dirichlet" in split[1]:
                    self.model_components[comp]["r"][j] = param[i]
                    j += 1

            tx = dirichlet(self.model_components[comp]["r"],
                           self.model_components[comp]["alpha"])

            self.model_components[comp]["tx"] = tx
