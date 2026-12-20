"""Material models used throughout the project.

Every constant here comes from a published source; the source is named next to it.
Wavelengths are in micrometres, temperatures in kelvin.

Sources
-------
SiO2 Sellmeier : I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965), doi:10.1364/JOSA.55.001205
Si3N4 Sellmeier: K. Luke et al., Opt. Lett. 40, 4823 (2015), doi:10.1364/OL.40.004823
                 (LPCVD stoichiometric Si3N4; the same deposition route as TriPleX)
Thermo-optic   : A. Arbabi and L. L. Goddard, Opt. Lett. 38, 3878 (2013),
                 doi:10.1364/OL.38.003878 -- dn/dT(Si3N4) = 2.45e-5 /K, dn/dT(SiO2) = 0.95e-5 /K
                 measured with microring resonances near 1550 nm at room temperature.
"""
from __future__ import annotations

import numpy as np

T_REF = 295.0  # K, reference temperature of the Sellmeier fits (room temperature)

DNDT_SIN = 2.45e-5   # 1/K, Arbabi & Goddard 2013
DNDT_SIO2 = 0.95e-5  # 1/K, Arbabi & Goddard 2013


def n_sio2(lam_um, T=T_REF):
    """Refractive index of fused silica (Malitson 1965) with a linear thermo-optic term."""
    l2 = np.asarray(lam_um, dtype=float) ** 2
    n2 = (1 + 0.6961663 * l2 / (l2 - 0.0684043 ** 2)
            + 0.4079426 * l2 / (l2 - 0.1162414 ** 2)
            + 0.8974794 * l2 / (l2 - 9.896161 ** 2))
    return np.sqrt(n2) + DNDT_SIO2 * (T - T_REF)


def n_sin(lam_um, T=T_REF):
    """Refractive index of LPCVD Si3N4 (Luke et al. 2015) with a linear thermo-optic term."""
    l2 = np.asarray(lam_um, dtype=float) ** 2
    n2 = 1 + 3.0249 * l2 / (l2 - 0.1353406 ** 2) + 40314 * l2 / (l2 - 1239.842 ** 2)
    return np.sqrt(n2) + DNDT_SIN * (T - T_REF)
