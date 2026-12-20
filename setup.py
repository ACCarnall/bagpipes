from setuptools import setup, find_packages
from codecs import open
from os import path

here = path.abspath(path.dirname(__file__))

# Get the long description from the README file
with open(path.join(here, 'README.rst'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='bagpipes',

    version='1.5.1',

    description='Galaxy spectral fitting',

    long_description=long_description,

    url='https://bagpipes.readthedocs.io',

    author='Adam Carnall',

    author_email='adamc@roe.ac.uk',

    packages=["bagpipes", "bagpipes.fitting", "bagpipes.catalogue",
              "bagpipes.models", "bagpipes.filters", "bagpipes.input",
              "bagpipes.plotting", "bagpipes.models.making",
              "bagpipes.torch_fitting"],

    include_package_data=True,

    python_requires=">=3.10",

    # numpy>=2.0 for np.trapezoid; the other minimums are the first
    # releases built against numpy 2.
    install_requires=["numpy>=2.0", "scipy>=1.13", "astropy>=6.1",
                      "matplotlib>=3.8.4", "h5py>=3.11", "pandas>=2.2.2",
                      "corner", "pymultinest>=2.11", "spectres>=3.0.0",
                      "nautilus-sampler>=1.0.2"],

    # For the pocoMC sampler with the PyTorch model (bagpipes.torch_fitting)
    extras_require={"pocomc": ["torch", "pocomc>=1.1"]},

    project_urls={
        "readthedocs": "https://bagpipes.readthedocs.io",
        "GitHub": "https://github.com/ACCarnall/bagpipes",
        "ArXiv": "https://arxiv.org/abs/1712.04452"
    }
)
