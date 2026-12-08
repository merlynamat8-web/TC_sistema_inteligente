"""
Módulo 2: Conocimiento e Incertidumbre
Sistema de inferencia difusa (Opción A) para apoyo a la decisión.

Autora: Merlyn Amat Fleitas
Grupo: 401
Facultad: FTE
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


class FuzzySupport:
    """
    Sistema difuso que recibe la probabilidad de malignidad del SVM
    y dos variables normalizadas, y devuelve un riesgo final y una
    señal de revisión humana.
    """

    def __init__(self):
        prob = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "prob_maligno")
        area = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "area_norm")
        conc = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "concavidad_norm")
        riesgo = ctrl.Consequent(np.arange(0, 101, 1), "riesgo_final")

        for v in (prob, area, conc):
            v["baja"] = fuzz.trimf(v.universe, [0, 0, 0.45])
            v["media"] = fuzz.trimf(v.universe, [0.25, 0.5, 0.75])
            v["alta"] = fuzz.trimf(v.universe, [0.55, 1, 1])

        riesgo["bajo"] = fuzz.trimf(riesgo.universe, [0, 0, 35])
        riesgo["medio"] = fuzz.trimf(riesgo.universe, [30, 50, 70])
        riesgo["alto"] = fuzz.trimf(riesgo.universe, [65, 100, 100])

        rules = [
            ctrl.Rule(prob["alta"], riesgo["alto"]),
            ctrl.Rule(prob["media"] & area["alta"], riesgo["alto"]),
            ctrl.Rule(prob["media"] & conc["alta"], riesgo["alto"]),
            ctrl.Rule(area["alta"] & conc["alta"], riesgo["alto"]),
            ctrl.Rule(prob["media"], riesgo["medio"]),
            ctrl.Rule(prob["baja"] & area["media"], riesgo["medio"]),
            ctrl.Rule(prob["baja"] & area["baja"], riesgo["bajo"]),
        ]

        self.sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

    def evaluate(self, prob_maligno, area_norm, concavidad_norm):
        prob_maligno = float(np.clip(prob_maligno, 0, 1))
        area_norm = float(np.clip(area_norm, 0, 1))
        concavidad_norm = float(np.clip(concavidad_norm, 0, 1))

        self.sim.input["prob_maligno"] = prob_maligno
        self.sim.input["area_norm"] = area_norm
        self.sim.input["concavidad_norm"] = concavidad_norm
        self.sim.compute()

        risk = float(self.sim.output["riesgo_final"])
        revision = bool(35 <= risk <= 70 or abs(prob_maligno - 0.5) < 0.15)
        return {"riesgo_final": risk, "revision_humana": revision}


if __name__ == "__main__":
    fuzzy = FuzzySupport()
    print("=== Módulo 2: Sistema difuso ===\n")
    for p, a, c in [(0.90, 0.85, 0.80), (0.55, 0.50, 0.50), (0.10, 0.20, 0.15)]:
        r = fuzzy.evaluate(p, a, c)
        print(f"prob={p:.2f} → riesgo={r['riesgo_final']:.1f} | revisión={r['revision_humana']}")