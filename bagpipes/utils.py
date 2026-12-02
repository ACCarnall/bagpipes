from __future__ import print_function, division, absolute_import

import os
import numpy as np
from astropy.cosmology import FlatLambdaCDM


def make_dirs(run="."):
    """ Make local Bagpipes directory structure in working dir. """

    if not os.path.exists(working_dir + "/pipes"):
        os.mkdir(working_dir + "/pipes")

    if not os.path.exists(working_dir + "/pipes/plots"):
        os.mkdir(working_dir + "/pipes/plots")

    if not os.path.exists(working_dir + "/pipes/posterior"):
        os.mkdir(working_dir + "/pipes/posterior")

    if not os.path.exists(working_dir + "/pipes/cats"):
        os.mkdir(working_dir + "/pipes/cats")

    if run != ".":
        if not os.path.exists("pipes/posterior/" + run):
            os.mkdir("pipes/posterior/" + run)

        if not os.path.exists("pipes/plots/" + run):
            os.mkdir("pipes/plots/" + run)


def make_bins(midpoints, make_rhs=False):
    """ A general function for turning an array of bin midpoints into an
    array of bin left hand side positions and bin widths. Splits the
    distance between bin midpoints equally in linear space.

    Parameters
    ----------

    midpoints : numpy.ndarray
        Array of bin midpoint positions

    make_rhs : bool
        Whether to add the position of the right hand side of the final
        bin to bin_lhs, defaults to false.
    """

    bin_widths = np.zeros_like(midpoints)

    if make_rhs:
        bin_lhs = np.zeros(midpoints.shape[0]+1)
        bin_lhs[0] = midpoints[0] - (midpoints[1]-midpoints[0])/2
        bin_widths[-1] = (midpoints[-1] - midpoints[-2])
        bin_lhs[-1] = midpoints[-1] + (midpoints[-1]-midpoints[-2])/2
        bin_lhs[1:-1] = (midpoints[1:] + midpoints[:-1])/2
        bin_widths[:-1] = bin_lhs[1:-1]-bin_lhs[:-2]

    else:
        bin_lhs = np.zeros_like(midpoints)
        bin_lhs[0] = midpoints[0] - (midpoints[1]-midpoints[0])/2
        bin_widths[-1] = (midpoints[-1] - midpoints[-2])
        bin_lhs[1:] = (midpoints[1:] + midpoints[:-1])/2
        bin_widths[:-1] = bin_lhs[1:]-bin_lhs[:-1]

    return bin_lhs, bin_widths


# Set up necessary variables for cosmological calculations.
cosmo = FlatLambdaCDM(H0=70., Om0=0.3)
z_array = np.arange(0., 100., 0.01)
age_at_z = cosmo.age(z_array).value
ldist_at_z = cosmo.luminosity_distance(z_array).value

install_dir = os.path.dirname(os.path.realpath(__file__))
grid_dir = install_dir + "/models/grids"
working_dir = os.getcwd()


def parse_fit_instructions(text):
    """ Safely rebuild a fit_instructions dictionary from the string saved
    in a posterior file (str() of the dictionary). Only literals (dicts,
    lists, tuples, numbers, strings, True/False/None), inf and nan, and the
    numpy reprs array([...], dtype=...) and np.float64(...) etc. with literal
    arguments are accepted. Anything else raises ValueError, so a file can
    never run code when it is loaded (previously this used eval). """

    import ast

    names = {"inf": np.inf, "nan": np.nan, "True": True, "False": False,
             "None": None}

    def func_name(node):
        if isinstance(node, ast.Name):
            return node.id
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("np", "numpy")):
            return node.attr
        return None

    def build(node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if (isinstance(node, ast.Attribute)
                and func_name(node) in ("inf", "nan")):
            return names[func_name(node)]
        if isinstance(node, ast.Dict):
            return {build(k): build(v) for k, v in zip(node.keys,
                                                       node.values)}
        if isinstance(node, ast.Tuple):
            return tuple(build(e) for e in node.elts)
        if isinstance(node, ast.List):
            return [build(e) for e in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub,
                                                                  ast.UAdd)):
            value = build(node.operand)
            if isinstance(value, (int, float)) and not isinstance(value,
                                                                  bool):
                return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call):
            name = func_name(node.func)
            args = [build(a) for a in node.args]
            kwargs = {k.arg: k.value for k in node.keywords}
            if name == "array" and len(args) == 1 and set(kwargs) <= {"dtype"}:
                dtype = kwargs.get("dtype")
                if dtype is not None:
                    # A string ('<U8') or a numpy type name (float32).
                    if isinstance(dtype, ast.Constant):
                        dtype = dtype.value
                    else:
                        dtype = func_name(dtype)
                    if not isinstance(dtype, str):
                        raise ValueError("Unexpected dtype in saved "
                                         "fit_instructions.")
                    dtype = np.dtype(dtype)
                return np.array(args[0], dtype=dtype)
            if (name in ("float64", "float32", "float16", "int64", "int32",
                         "int16", "int8", "uint64", "uint32", "uint16",
                         "uint8", "bool_", "str_") and len(args) == 1
                    and not kwargs):
                return getattr(np, name)(args[0])
        raise ValueError("Unexpected content in saved fit_instructions: "
                         + ast.dump(node)[:200])

    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError:
        raise ValueError("Saved fit_instructions could not be parsed.")

    result = build(tree.body)
    if not isinstance(result, dict):
        raise ValueError("Saved fit_instructions is not a dictionary.")

    return result
