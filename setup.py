from setuptools import setup, find_packages
from codecs import open
from os import path

here = path.abspath(path.dirname(__file__))

# Get the long description from the README file
with open(path.join(here, 'README.rst'), encoding='utf-8') as f:
    long_description = f.read()

setup(
    name='bagpipes',

    version='1.5.0',

    description='Galaxy spectral fitting',

    long_description=long_description,

    url='https://bagpipes.readthedocs.io',

    author='Adam Carnall',

    author_email='adamc@roe.ac.uk',

    packages=["bagpipes", "bagpipes.fitting", "bagpipes.catalogue",
              "bagpipes.models", "bagpipes.filters", "bagpipes.input",
              "bagpipes.plotting", "bagpipes.models.making", "bagpipes.moons",
              "bagpipes.torch_fitting"],

    include_package_data=True,

    install_requires=["numpy", "corner", "pymultinest>=2.11", "h5py", "pandas",
                      "astropy", "matplotlib>=2.2.2", "scipy", "msgpack",
                      "spectres>=3.0.0", "nautilus-sampler>=1.0.2"],

    # For the pocoMC sampler with the PyTorch model (bagpipes.torch_fitting)
    extras_require={"pocomc": ["torch", "pocomc"]},

    project_urls={
        "readthedocs": "https://bagpipes.readthedocs.io",
        "GitHub": "https://github.com/ACCarnall/bagpipes",
        "ArXiv": "https://arxiv.org/abs/1712.04452"
    }
)
