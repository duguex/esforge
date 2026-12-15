"""ORCA 7 quantum-chemistry input tools.

The public package name is deliberately ``orca_qc`` so it cannot collide
with the ORCA executable or its installation under ``~/.orca``.
"""

from dft_utils.ir import CalcIR

__all__ = ["CalcIR"]
__version__ = "0.1.0"
