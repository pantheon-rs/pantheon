"""Writes scipy_reference.rs: outside answers for atlas's Euler sequences
and matrix exponential, from SciPy. Run by hand, not in CI:

    python3 -m venv /tmp/ref && /tmp/ref/bin/pip install scipy==1.18.1
    /tmp/ref/bin/python crates/atlas/tests/geometry/scipy_reference.py \
        > crates/atlas/tests/geometry/scipy_reference.rs
    cargo fmt -p atlas

SciPy's upper-case sequences are intrinsic, as atlas's are, and
`as_matrix()` maps body-frame vectors to the reference frame.
"""

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

SEQUENCES = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX",
             "XYX", "XZX", "YXY", "YZY", "ZXZ", "ZYZ"]
ANGLES = [(0.3, -0.4, 1.2), (-2.5, 1.1, 0.05), (1.7, 0.6, -3.0)]


def mat(m):
    """Row-major literal."""
    return "[" + ", ".join(repr(float(x)) for x in np.asarray(m).ravel()) + "]"


print(f"//! Outside answers from `SciPy` {scipy.__version__}, written by `scipy_reference.py`; do not edit.")
print()
print("#![allow(clippy::unreadable_literal)] // Printed by Python's repr, digit for digit.")
print()
print("/// A sequence's name, angles `[e1, e2, e3]`, row-major matrix and `[w, x, y, z]`.")
print("pub type EulerCase = (&'static str, [f64; 3], [f64; 9], [f64; 4]);")
print()
print("pub const EULER: &[EulerCase] = &[")
for seq in SEQUENCES:
    for angles in ANGLES:
        r = Rotation.from_euler(seq, angles)
        x, y, z, w = (float(c) for c in r.as_quat())
        print(f'    ("{seq}", {list(angles)}, {mat(r.as_matrix())}, [{w!r}, {x!r}, {y!r}, {z!r}]),')
print("];")

rng = np.random.default_rng(20261207)
a = rng.standard_normal((4, 4)) - 3.0 * np.eye(4)
assert np.all(np.linalg.eigvals(a).real < 0)
print("// A random stable 4x4 matrix and scipy.linalg.expm of it, row-major.")
print(f"pub const EXPM_A: [f64; 16] = {mat(a)};")
print(f"pub const EXPM_EXP_A: [f64; 16] = {mat(expm(a))};")
b = 7.0 * rng.standard_normal((3, 3))
print("// A 3x3 matrix with a 1-norm past theta_13, so squarings are needed.")
print(f"pub const EXPM_B: [f64; 9] = {mat(b)};")
print(f"pub const EXPM_EXP_B: [f64; 9] = {mat(expm(b))};")
