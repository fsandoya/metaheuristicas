"""Código B.1: el recubrimiento de conjuntos (ecuación 4.1) con
HiGHS, a través de ``scipy.optimize.milp`` (sección B.1).

La matriz A se da completa, como lista de filas o arreglo de numpy:
a[i][j] = 1 si el subconjunto j contiene al elemento i. Para modelos
con miles de columnas conviene una matriz dispersa, como en el
Código 15.1.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


# [recubrimiento_ini]
def recubrimiento_highs(
    a: Sequence[Sequence[int]], costos: Sequence[float]
) -> tuple[list[int], float]:
    """Resuelve min c x sujeto a A x >= 1, x binaria (ecuación 4.1).
    Devuelve los subconjuntos elegidos y el costo."""
    a = np.asarray(a, dtype=float)
    n = a.shape[1]
    res = milp(
        np.asarray(costos, dtype=float),  # c
        constraints=LinearConstraint(a, 1, np.inf),  # 1 <= A x
        integrality=np.ones(n),  # todas las variables son enteras
        bounds=Bounds(0, 1),  # 0 <= x_j <= 1
        options={"mip_rel_gap": 0.0},  # cerrar el gap del todo
    )
    if res.status != 0:  # 0: óptimo demostrado
        raise ValueError(res.message)
    elegidos = [j for j in range(n) if res.x[j] > 0.5]
    return elegidos, float(res.fun)
# [recubrimiento_fin]
