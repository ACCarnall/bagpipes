""" PyTorch implementation of the bagpipes model, evaluating batches of
models on the CPU or a GPU (including Apple silicon), with the pocoMC
sampler for fitting.

Supported: stellar and nebular emission (fesc = 0, t_bc = 0.01 Gyr),
the burst, constant, exponential, delayed, const_exp, lognormal and
dblplaw star-formation histories, delta-function chemical enrichment,
Calzetti and Salim dust attenuation (with birth-cloud eta), energy-balance
dust emission, IGM absorption, photometry and spectroscopy. Spectra can
have a velocity dispersion (veldisp) and a fixed resolution curve
(R_curve), and be fitted with polynomial_bayesian or polynomial_max_like
calibration and white_scaled noise models (not Gaussian process noise,
covariance matrices or fitted resolution calibration).
"""

from .model import photometric_model, get_device
from .sampling import pocomc_fit
