# -*- coding: utf-8 -*-
"""Integration tests: the paper tools as first-class framework citizens (v2.5.0).

Verifies that the paper wind fields, planners and vehicles are selectable and
runnable through the MAIN pipeline (framework / missions / GUI registries) —
not just through the reproduction package.
"""
import math
import unittest

import numpy as np

from aeroendure.vehicles import EnvironmentState
from aeroendure.energy import LithiumBattery
from aeroendure.framework import AeroEndureFramework
from aeroendure.paper_environments import (PAPER_ENVIRONMENTS,
                                           HorizontalShearEnvironment,
                                           UpdraftBandEnvironment,
                                           SyntheticTerrainWindEnvironment,
                                           UncertainGaussianFieldEnvironment,
                                           DynamicVortexWindEnvironment)
from aeroendure.paper_planners import (PAPER_MISSIONS, RRTStarMission,
                                       GridAStarMission, WALPAMission)
from aeroendure.paper_vehicles import (PAPER_VEHICLES, PaperFixedWing,
                                       PADAFlyingWing, QuadP3)
from aeroendure.paper_estimators import NDOBEstimator, OnlineWindMap


class EnvironmentIntegrationTests(unittest.TestCase):
    def test_registry_and_contract(self):
        self.assertEqual(len(PAPER_ENVIRONMENTS), 5)
        for cls in PAPER_ENVIRONMENTS.values():
            env = cls(seed=1)
            st = env.update_state(0.0, (10.0, 20.0, 100.0))
            self.assertIn("wind_vec", st)
            self.assertEqual(len(np.asarray(st["wind_vec"])), 3)
            st2 = env.step(1.0, (10.0, 20.0, 100.0))
            self.assertGreaterEqual(st2["air_density"], 0.0)

    def test_fields_match_their_models(self):
        shear = HorizontalShearEnvironment(5.0)
        np.testing.assert_allclose(shear.wind((0, -100, 300)), [5, 0, 0])
        np.testing.assert_allclose(shear.wind((0, 100, 300)), [-5, 0, 0])
        up = UpdraftBandEnvironment(5.0, x0=900.0)
        np.testing.assert_allclose(up.wind((1000, 0, 300)), [0, 0, 5])
        np.testing.assert_allclose(up.wind((0, 0, 300)), [0, 0, 0])
        dyn = DynamicVortexWindEnvironment(V0=5.0)
        self.assertGreater(float(np.linalg.norm(dyn.wind((400, 400, 5)))), 0.0)
        dyn.advance()

    def test_repro_and_framework_winds_agree(self):
        from aeroendure.repro.common import (HorizontalShear, UpdraftBand,
                                            SyntheticTerrainWind)
        pts = np.array([[100.0, 200.0, 300.0], [-100.0, -200.0, 500.0]])
        r = HorizontalShear(5.0).wind_at(0.0, pts)
        e = np.array([HorizontalShearEnvironment(5.0).wind(p) for p in pts])
        np.testing.assert_allclose(r, e)
        r = UpdraftBand(5.0, x0=900.0).wind_at(0.0, np.array([[1000.0, 0.0, 300.0]]))
        e = np.array([UpdraftBandEnvironment(5.0, x0=900.0).wind((1000.0, 0.0, 300.0))])
        np.testing.assert_allclose(r, e)
        r = SyntheticTerrainWind(base_speed=8.0, cap_to_vair=12.0).wind_at(0.0, pts)
        e = np.array([SyntheticTerrainWindEnvironment(base_speed=8.0,
                                                      cap_to_vair=12.0).wind(p) for p in pts])
        np.testing.assert_allclose(r, e, atol=1e-12)


class PlannerIntegrationTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(PAPER_MISSIONS), 3)

    def test_rrtstar_mission_through_framework(self):
        env = HorizontalShearEnvironment(5.0)
        mission = RRTStarMission(start=(-1000.0, -100.0, 300.0, 0.0),
                                  goal=(2000.0, 100.0, 300.0, 0.0),
                                  objective="eg", max_iter=400, seed=2024)
        fw = AeroEndureFramework(env, mission, PaperFixedWing(),
                                  LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
                                  v_baseline=15.0, v_bounds=(10.0, 20.0), N=60)
        self.assertEqual(fw.plan.meta["planner"], "rrt_star_eg")
        self.assertGreater(fw.plan.distance_m[-1], 1000.0)
        res = fw.evaluate(fw.v_baseline * np.ones(fw.N))
        self.assertGreater(res.E_total_Wh, 0.0)
        self.assertLess(res.E_total_Wh, 100.0)     # 3 km at the paper's 310 W scale

    def test_grid_astar_mission_through_framework(self):
        env = UncertainGaussianFieldEnvironment(seed=5)
        mission = GridAStarMission(objective="risk", seed=5)
        fw = AeroEndureFramework(env, mission, PaperFixedWing(),
                                 LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
                                 v_baseline=12.0, v_bounds=(6.0, 18.0), N=60)
        self.assertEqual(fw.plan.meta["planner"], "astar26_risk")
        res = fw.evaluate(fw.v_baseline * np.ones(fw.N))
        self.assertGreater(res.E_total_Wh, 0.0)

    def test_walpa_mission_through_framework(self):
        env = DynamicVortexWindEnvironment(seed=3)
        mission = WALPAMission(objective="wa_lpa", seed=3)
        fw = AeroEndureFramework(env, mission, PaperFixedWing(),
                                  LithiumBattery(V_nom=22.2, Q_nom_Ah=10.0),
                                  v_baseline=15.0, v_bounds=(10.0, 20.0), N=60)
        # WA-LPA* routes are ~1600 m (paper scale)
        self.assertGreater(fw.plan.distance_m[-1], 1000.0)
        res = fw.evaluate(fw.v_baseline * np.ones(fw.N))
        self.assertGreater(res.E_total_Wh, 0.0)


class VehicleIntegrationTests(unittest.TestCase):
    def test_registry_and_defaults(self):
        self.assertEqual(len(PAPER_VEHICLES), 3)
        fw = PaperFixedWing()
        # P1 Table I level power: P_c + D V_A / c_T = 60 + 5*15/0.3 = 310 W
        _Va, P = fw.eval_power(np.array([15.0]), EnvironmentState(
            wind_vec=(5.0, 0.0, 0.0), air_density=1.225))[:2]
        self.assertAlmostEqual(float(P[0]), 310.0, places=6)

    def test_pada_calibrated_points(self):
        pada = PADAFlyingWing()
        _Va, P = pada.eval_power(np.array([13.0, 16.0]), EnvironmentState(
            wind_vec=(0, 0, 0), air_density=1.225))[:2]
        self.assertAlmostEqual(float(P[0]), 2.07 * 13.0, places=3)   # 26.9 W
        self.assertAlmostEqual(float(P[1]), 1.33 * 16.0, places=3)   # 21.3 W
        met = pada.holding_metrics()
        self.assertAlmostEqual(met["circular_round_s"], 14.49, delta=0.02)

    def test_quad_p3_power(self):
        q = QuadP3()
        _Va, P = q.power_profile(np.array([0.5, 2.0]), EnvironmentState(
            wind_vec=(0, 0, 0), air_density=1.225))
        self.assertTrue(np.all(P > 0))
        self.assertLess(float(P.max()), 100.0)     # hover-scale power for 459 g


class EstimatorIntegrationTests(unittest.TestCase):
    def test_ndob_converges_to_true_wind(self):
        est = NDOBEstimator()
        v, w, d = np.array([2.0, 0.0]), np.array([-3.0, 0.0]), 0.45
        a_T = d * (v - w)
        for _ in range(300):
            est.update(v, a_T, 0.01)
        np.testing.assert_allclose(est.w_hat, w, atol=1e-4)   # fwd-Euler residue

    def test_wind_map_fill_and_query(self):
        wmap = OnlineWindMap(delta=1.0, origin=(-10.0, -10.0))
        for i in range(20):
            wmap.add_sample((i * 0.1, 0.0), np.array([-3.0, 0.5]))
        q = wmap.query((1.0, 0.0))
        self.assertIsNotNone(q)
        np.testing.assert_allclose(q, [-3.0, 0.5], atol=0.5)
        self.assertGreaterEqual(wmap.coverage(), 2)   # 2 m span at delta=1 m


class GUIRegistryTests(unittest.TestCase):
    """The paper entries must be selectable from the real GUI registries."""

    def test_mission_and_vehicle_field_maps_cover_paper_entries(self):
        import re
        from aeroendure import gui as gui_mod
        for key in PAPER_MISSIONS:
            base = key.split(" (")[0]
            self.assertIn(key, gui_mod.MISSION_FIELDS,
                          msg="mission field map missing %r" % key)
        for key in PAPER_VEHICLES:
            self.assertIn(key, gui_mod.VEHICLE_FIELDS,
                          msg="vehicle field map missing %r % key")
        for key in ("PathPlannerMission: RRTStar (P1)",
                    "PathPlannerMission: Grid A* (P4)",
                    "PathPlannerMission: WA-LPA* (P5)"):
            self.assertIn(key, gui_mod.MISSION_STUDY_GUIDANCE)


if __name__ == "__main__":
    unittest.main()
