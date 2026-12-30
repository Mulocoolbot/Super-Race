#!/usr/bin/env python3
"""Deterministic generator for assets/calendar.json (24 GP rounds) and all 24 schema-v2 tracks.

Preserves Sprint 3 Monza centerline faithfully (migrated to Bevy Y-Up: x, elevation, -y) so all
existing Monza tests and Sprint 2 driver_policy.json remain compatible.
Generates 23 distinct non-self-intersecting closed Catmull-Rom circuits for the remaining rounds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
TRACKS_DIR = ASSETS_DIR / "tracks"
CALENDAR_PATH = ASSETS_DIR / "calendar.json"

POINTS_TABLE = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]

# (round, slug, official_name, country_code, biome_id, lighting_profile, lap_length_target_m,
#  full_race_laps, altitude_m, is_street, direction, month, climate_zone, amb_range, sol_range,
#  probs[dry, d2w, w2d, chg], pit_loss, wear, abrasion, brake, overtake, sc_prob, tyre_stress,
#  shape_seed, shape_style)
CIRCUITS: list[dict[str, Any]] = [
    dict(round=1, slug="melbourne", name="Albert Park Circuit", cc="AUS", biome="european_parkland", light="afternoon", target_len=5278.0, laps=58, alt=10.0, street=True, dir="clockwise", month=3, czone="SubtropicalCoastal", amb=[18.0, 26.0], sol=[10.0, 16.0], probs=[0.74, 0.10, 0.08, 0.08], pit_loss=20.0, wear=0.52, abr=0.48, brk=0.55, ovt=0.55, sc=0.62, ts=0.58, harmonics=[(0.18, 2, 0.2), (0.09, 3, 1.1), (0.06, 5, -0.4), (0.04, 7, 0.8)]),
    dict(round=2, slug="shanghai", name="Shanghai International Circuit", cc="CHN", biome="modern_stadium", light="afternoon", target_len=5451.0, laps=56, alt=5.0, street=False, dir="clockwise", month=4, czone="SubtropicalCoastal", amb=[16.0, 24.0], sol=[8.0, 15.0], probs=[0.72, 0.12, 0.08, 0.08], pit_loss=22.5, wear=0.64, abr=0.62, brk=0.62, ovt=0.42, sc=0.45, ts=0.72, harmonics=[(0.22, 2, 0.6), (0.12, 3, -0.8), (0.07, 4, 1.4), (0.04, 6, 0.3)]),
    dict(round=3, slug="suzuka", name="Suzuka International Racing Course", cc="JPN", biome="alpine_elevation", light="afternoon", target_len=5807.0, laps=53, alt=45.0, street=False, dir="clockwise", month=4, czone="ForestValley", amb=[15.0, 23.0], sol=[9.0, 15.0], probs=[0.66, 0.14, 0.10, 0.10], pit_loss=22.8, wear=0.78, abr=0.80, brk=0.50, ovt=0.68, sc=0.48, ts=0.88, harmonics=[(0.24, 2, -0.5), (0.14, 3, 0.7), (0.09, 5, 1.2), (0.05, 6, -1.0)]),
    dict(round=4, slug="sakhir", name="Bahrain International Circuit", cc="BRN", biome="desert_night", light="twilight_to_night", target_len=5412.0, laps=57, alt=12.0, street=False, dir="clockwise", month=4, czone="Desert", amb=[24.0, 32.0], sol=[4.0, 9.0], probs=[0.95, 0.02, 0.01, 0.02], pit_loss=23.2, wear=0.82, abr=0.88, brk=0.78, ovt=0.35, sc=0.38, ts=0.84, harmonics=[(0.28, 2, 0.0), (0.10, 3, 1.5), (0.06, 4, -0.6), (0.04, 6, 1.1)]),
    dict(round=5, slug="jeddah", name="Jeddah Corniche Circuit", cc="KSA", biome="desert_night", light="night", target_len=6174.0, laps=50, alt=8.0, street=True, dir="counterclockwise", month=4, czone="Desert", amb=[26.0, 33.0], sol=[2.0, 5.0], probs=[0.96, 0.02, 0.01, 0.01], pit_loss=21.5, wear=0.42, abr=0.38, brk=0.48, ovt=0.48, sc=0.78, ts=0.52, harmonics=[(0.32, 2, 0.3), (0.11, 4, 0.9), (0.06, 6, -0.5), (0.03, 8, 1.2)]),
    dict(round=6, slug="miami", name="Miami International Autodrome", cc="USA", biome="modern_stadium", light="afternoon", target_len=5412.0, laps=57, alt=3.0, street=True, dir="counterclockwise", month=5, czone="SubtropicalCoastal", amb=[26.0, 33.0], sol=[12.0, 19.0], probs=[0.72, 0.12, 0.06, 0.10], pit_loss=22.0, wear=0.58, abr=0.54, brk=0.68, ovt=0.46, sc=0.55, ts=0.64, harmonics=[(0.25, 2, -0.3), (0.13, 3, 0.4), (0.08, 4, -1.2), (0.04, 7, 0.6)]),
    dict(round=7, slug="imola", name="Autodromo Enzo e Dino Ferrari", cc="ITA", biome="european_parkland", light="afternoon", target_len=4909.0, laps=63, alt=47.0, street=False, dir="counterclockwise", month=5, czone="Mediterranean", amb=[18.0, 26.0], sol=[10.0, 17.0], probs=[0.68, 0.12, 0.10, 0.10], pit_loss=27.5, wear=0.54, abr=0.58, brk=0.62, ovt=0.74, sc=0.56, ts=0.60, harmonics=[(0.20, 2, 0.8), (0.12, 3, -1.0), (0.08, 5, 0.5), (0.04, 6, 1.3)]),
    dict(round=8, slug="monaco", name="Circuit de Monaco", cc="MON", biome="urban_street", light="afternoon", target_len=3337.0, laps=78, alt=15.0, street=True, dir="clockwise", month=5, czone="Mediterranean", amb=[20.0, 27.0], sol=[10.0, 16.0], probs=[0.78, 0.08, 0.06, 0.08], pit_loss=24.0, wear=0.32, abr=0.28, brk=0.72, ovt=0.95, sc=0.82, ts=0.36, harmonics=[(0.16, 2, -0.7), (0.12, 3, 1.1), (0.09, 4, -0.4), (0.06, 7, 0.9)]),
    dict(round=9, slug="barcelona", name="Circuit de Barcelona-Catalunya", cc="ESP", biome="modern_stadium", light="afternoon", target_len=4657.0, laps=66, alt=110.0, street=False, dir="clockwise", month=6, czone="Mediterranean", amb=[23.0, 31.0], sol=[13.0, 20.0], probs=[0.84, 0.06, 0.05, 0.05], pit_loss=22.4, wear=0.84, abr=0.82, brk=0.56, ovt=0.58, sc=0.36, ts=0.88, harmonics=[(0.22, 2, 0.4), (0.11, 3, -0.3), (0.07, 5, 1.0), (0.03, 6, -0.8)]),
    dict(round=10, slug="montreal", name="Circuit Gilles-Villeneuve", cc="CAN", biome="european_parkland", light="afternoon", target_len=4361.0, laps=70, alt=13.0, street=True, dir="clockwise", month=6, czone="ForestValley", amb=[18.0, 27.0], sol=[10.0, 16.0], probs=[0.66, 0.14, 0.08, 0.12], pit_loss=18.5, wear=0.44, abr=0.42, brk=0.90, ovt=0.44, sc=0.68, ts=0.48, harmonics=[(0.30, 2, 0.2), (0.08, 4, 1.5), (0.05, 6, -0.7), (0.02, 8, 0.4)]),
    dict(round=11, slug="spielberg", name="Red Bull Ring", cc="AUT", biome="alpine_elevation", light="afternoon", target_len=4318.0, laps=71, alt=677.0, street=False, dir="clockwise", month=6, czone="Alpine", amb=[18.0, 28.0], sol=[11.0, 18.0], probs=[0.68, 0.12, 0.08, 0.12], pit_loss=20.6, wear=0.58, abr=0.60, brk=0.76, ovt=0.34, sc=0.44, ts=0.64, harmonics=[(0.26, 2, -0.4), (0.15, 3, 0.5), (0.06, 4, 1.1), (0.03, 5, -0.6)]),
    dict(round=12, slug="silverstone", name="Silverstone Circuit", cc="GBR", biome="european_parkland", light="afternoon", target_len=5891.0, laps=52, alt=153.0, street=False, dir="clockwise", month=7, czone="ForestValley", amb=[16.0, 24.0], sol=[8.0, 15.0], probs=[0.62, 0.14, 0.10, 0.14], pit_loss=20.4, wear=0.80, abr=0.84, brk=0.44, ovt=0.40, sc=0.46, ts=0.90, harmonics=[(0.20, 2, 1.0), (0.13, 3, -0.6), (0.08, 5, 0.2), (0.04, 7, -1.1)]),
    dict(round=13, slug="spa", name="Circuit de Spa-Francorchamps", cc="BEL", biome="alpine_elevation", light="afternoon", target_len=7004.0, laps=44, alt=400.0, street=False, dir="clockwise", month=7, czone="ForestValley", amb=[15.0, 23.0], sol=[8.0, 15.0], probs=[0.54, 0.16, 0.12, 0.18], pit_loss=22.2, wear=0.74, abr=0.76, brk=0.52, ovt=0.36, sc=0.54, ts=0.82, harmonics=[(0.27, 2, -0.8), (0.14, 3, 0.9), (0.09, 4, -0.5), (0.05, 6, 0.7)]),
    dict(round=14, slug="hungaroring", name="Hungaroring", cc="HUN", biome="european_parkland", light="afternoon", target_len=4381.0, laps=70, alt=230.0, street=False, dir="clockwise", month=7, czone="Mediterranean", amb=[24.0, 34.0], sol=[14.0, 22.0], probs=[0.78, 0.08, 0.06, 0.08], pit_loss=21.2, wear=0.68, abr=0.64, brk=0.66, ovt=0.80, sc=0.38, ts=0.70, harmonics=[(0.18, 2, 0.5), (0.14, 3, 1.3), (0.08, 5, -0.9), (0.05, 6, 0.4)]),
    dict(round=15, slug="zandvoort", name="Circuit Zandvoort", cc="NED", biome="european_parkland", light="afternoon", target_len=4259.0, laps=72, alt=8.0, street=False, dir="clockwise", month=8, czone="ForestValley", amb=[17.0, 24.0], sol=[8.0, 14.0], probs=[0.64, 0.14, 0.10, 0.12], pit_loss=21.8, wear=0.76, abr=0.74, brk=0.50, ovt=0.76, sc=0.50, ts=0.80, harmonics=[(0.21, 2, -0.2), (0.13, 3, -1.2), (0.07, 4, 0.6), (0.05, 6, 1.4)]),
    dict(round=16, slug="monza", name="Autodromo Nazionale Monza", cc="ITA", biome="european_parkland", light="afternoon", target_len=5793.0, laps=53, alt=180.0, street=False, dir="clockwise", month=9, czone="Mediterranean", amb=[22.0, 30.0], sol=[12.0, 20.0], probs=[0.82, 0.08, 0.05, 0.05], pit_loss=23.5, wear=0.45, abr=0.48, brk=0.88, ovt=0.30, sc=0.42, ts=0.52, harmonics=[]),
    dict(round=17, slug="baku", name="Baku City Circuit", cc="AZE", biome="urban_street", light="afternoon", target_len=6003.0, laps=51, alt=28.0, street=True, dir="counterclockwise", month=9, czone="Mediterranean", amb=[20.0, 27.0], sol=[9.0, 15.0], probs=[0.84, 0.06, 0.05, 0.05], pit_loss=20.8, wear=0.40, abr=0.36, brk=0.82, ovt=0.38, sc=0.76, ts=0.46, harmonics=[(0.30, 2, 0.9), (0.10, 4, -0.8), (0.06, 5, 1.2), (0.04, 7, -0.3)]),
    dict(round=18, slug="singapore", name="Marina Bay Street Circuit", cc="SGP", biome="tropical_night", light="night", target_len=4940.0, laps=62, alt=5.0, street=True, dir="counterclockwise", month=10, czone="Tropical", amb=[27.0, 32.0], sol=[2.0, 5.0], probs=[0.56, 0.16, 0.12, 0.16], pit_loss=28.0, wear=0.62, abr=0.52, brk=0.86, ovt=0.82, sc=0.90, ts=0.66, harmonics=[(0.19, 2, -0.6), (0.12, 3, 0.8), (0.09, 5, -1.1), (0.05, 7, 0.5)]),
    dict(round=19, slug="cota", name="Circuit of the Americas", cc="USA", biome="modern_stadium", light="afternoon", target_len=5513.0, laps=56, alt=160.0, street=False, dir="counterclockwise", month=10, czone="SubtropicalCoastal", amb=[22.0, 30.0], sol=[12.0, 18.0], probs=[0.80, 0.08, 0.06, 0.06], pit_loss=21.6, wear=0.76, abr=0.78, brk=0.64, ovt=0.42, sc=0.46, ts=0.80, harmonics=[(0.23, 2, 0.7), (0.13, 3, -0.5), (0.08, 5, 0.9), (0.04, 8, -0.7)]),
    dict(round=20, slug="mexico", name="Autodromo Hermanos Rodriguez", cc="MEX", biome="modern_stadium", light="afternoon", target_len=4304.0, laps=71, alt=2240.0, street=False, dir="clockwise", month=10, czone="Alpine", amb=[18.0, 25.0], sol=[13.0, 20.0], probs=[0.78, 0.10, 0.06, 0.06], pit_loss=21.8, wear=0.50, abr=0.46, brk=0.78, ovt=0.48, sc=0.48, ts=0.54, harmonics=[(0.26, 2, -0.9), (0.11, 3, 1.0), (0.07, 4, -0.2), (0.04, 6, 0.8)]),
    dict(round=21, slug="interlagos", name="Autodromo Jose Carlos Pace", cc="BRA", biome="alpine_elevation", light="afternoon", target_len=4309.0, laps=71, alt=785.0, street=False, dir="counterclockwise", month=11, czone="Tropical", amb=[19.0, 28.0], sol=[10.0, 18.0], probs=[0.52, 0.18, 0.12, 0.18], pit_loss=21.4, wear=0.64, abr=0.68, brk=0.58, ovt=0.38, sc=0.60, ts=0.68, harmonics=[(0.20, 2, 0.3), (0.14, 3, -0.9), (0.08, 4, 1.3), (0.04, 6, -0.4)]),
    dict(round=22, slug="las_vegas", name="Las Vegas Strip Circuit", cc="USA", biome="urban_street", light="night", target_len=6201.0, laps=50, alt=610.0, street=True, dir="counterclockwise", month=11, czone="Desert", amb=[10.0, 17.0], sol=[2.0, 4.0], probs=[0.92, 0.03, 0.02, 0.03], pit_loss=20.9, wear=0.36, abr=0.34, brk=0.84, ovt=0.32, sc=0.64, ts=0.44, harmonics=[(0.31, 2, 0.1), (0.10, 4, 0.6), (0.05, 6, -1.0), (0.03, 8, 0.2)]),
    dict(round=23, slug="lusail", name="Lusail International Circuit", cc="QAT", biome="desert_night", light="night", target_len=5419.0, laps=57, alt=12.0, street=False, dir="clockwise", month=11, czone="Desert", amb=[22.0, 28.0], sol=[2.0, 5.0], probs=[0.95, 0.02, 0.01, 0.02], pit_loss=22.6, wear=0.86, abr=0.82, brk=0.48, ovt=0.52, sc=0.40, ts=0.92, harmonics=[(0.22, 2, -0.1), (0.12, 3, 0.6), (0.08, 5, -0.7), (0.04, 6, 1.1)]),
    dict(round=24, slug="yas_marina", name="Yas Marina Circuit", cc="UAE", biome="desert_night", light="twilight_to_night", target_len=5281.0, laps=58, alt=6.0, street=False, dir="counterclockwise", month=12, czone="Desert", amb=[23.0, 29.0], sol=[4.0, 9.0], probs=[0.94, 0.02, 0.02, 0.02], pit_loss=21.8, wear=0.56, abr=0.52, brk=0.68, ovt=0.50, sc=0.44, ts=0.60, harmonics=[(0.24, 2, 0.4), (0.11, 3, -0.7), (0.07, 4, 0.9), (0.04, 5, -1.3)]),
]


def lighting_params(profile: str, biome: str) -> dict[str, Any]:
    if profile == "night":
        return {
            "sun_azimuth_deg": 220.0,
            "sun_elevation_start_deg": -8.0,
            "sun_elevation_end_deg": -10.0,
            "floodlights_enabled": True,
            "ambient_sky_tint_hex": "#101828" if biome != "tropical_night" else "#0F1E24",
            "prop_density": 0.90 if biome in ("urban_street", "tropical_night") else 0.72,
        }
    if profile == "twilight_to_night":
        return {
            "sun_azimuth_deg": 255.0,
            "sun_elevation_start_deg": 11.0,
            "sun_elevation_end_deg": -8.0,
            "floodlights_enabled": True,
            "ambient_sky_tint_hex": "#4A3248",
            "prop_density": 0.78,
        }
    tint = {
        "european_parkland": "#8EB4DE",
        "alpine_elevation": "#7FA8DB",
        "urban_street": "#A0B8D4",
        "modern_stadium": "#99BBE0",
        "desert_night": "#D0B498",
        "tropical_night": "#7EA6A8",
    }.get(biome, "#8EB4DE")
    return {
        "sun_azimuth_deg": 145.0,
        "sun_elevation_start_deg": 48.0,
        "sun_elevation_end_deg": 38.0,
        "floodlights_enabled": False,
        "ambient_sky_tint_hex": tint,
        "prop_density": 0.85 if biome in ("urban_street", "modern_stadium") else 0.75,
    }


def _catmull_rom_2d(p0, p1, p2, p3, u: float) -> tuple[float, float]:
    def knot(ti: float, a, b) -> float:
        return ti + math.sqrt(max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-4))

    t0 = 0.0
    t1 = knot(t0, p0, p1)
    t2 = knot(t1, p1, p2)
    t3 = knot(t2, p2, p3)
    t = t1 + u * (t2 - t1)

    def lp(a, b, ta: float, tb: float):
        d = tb - ta
        if abs(d) < 1e-6:
            return a
        w0 = (tb - t) / d
        w1 = (t - ta) / d
        return (w0 * a[0] + w1 * b[0], w0 * a[1] + w1 * b[1])

    a1 = lp(p0, p1, t0, t1)
    a2 = lp(p1, p2, t1, t2)
    a3 = lp(p2, p3, t2, t3)
    b1 = lp(a1, a2, t0, t2)
    b2 = lp(a2, a3, t1, t3)
    return lp(b1, b2, t1, t2)


def _polyline_length(pts: list[tuple[float, float, float]]) -> list[float]:
    s = [0.0]
    for i in range(1, len(pts)):
        d = math.hypot(pts[i][0] - pts[i - 1][0], pts[i][2] - pts[i - 1][2])
        s.append(s[-1] + d)
    return s


def _build_monza_nodes() -> tuple[list[dict[str, Any]], float, dict[str, Any], list[dict[str, Any]]]:
    old_path = TRACKS_DIR / "monza.json"
    old = json.loads(old_path.read_text(encoding="utf-8"))
    if "control_points" not in old and "spline" in old:
        # Already migrated to v2 — strip any duplicate team_id alias and preserve as-is.
        nodes = old["spline"]["control_nodes"]
        lap_len = old["meta"]["lap_length_m"]
        pl = old["pit_lane"]
        for pb in pl.get("pit_boxes", []):
            if "team_index" in pb and "team_id" in pb:
                pb.pop("team_id")
        return nodes, lap_len, pl, old["drs_zones"]
    cps = old["control_points"]

    dense_pts: list[tuple[float, float, float]] = []
    n = len(cps)
    sub = 24
    for i in range(n):
        p0, p1, p2, p3 = cps[(i - 1) % n], cps[i], cps[(i + 1) % n], cps[(i + 2) % n]
        for k in range(sub):
            u = k / sub
            x, y = _catmull_rom_2d((p0["x"], p0["y"]), (p1["x"], p1["y"]), (p2["x"], p2["y"]), (p3["x"], p3["y"]), u)
            elev = p1["elevation"] + (p2["elevation"] - p1["elevation"]) * u
            dense_pts.append((x, elev, -y))
    total_len = 0.0
    cum_s = [0.0]
    for i in range(1, len(dense_pts)):
        total_len += math.hypot(dense_pts[i][0] - dense_pts[i - 1][0], dense_pts[i][2] - dense_pts[i - 1][2])
        cum_s.append(total_len)
    total_len += math.hypot(dense_pts[0][0] - dense_pts[-1][0], dense_pts[0][2] - dense_pts[-1][2])

    # Compute s for each original control point
    cp_s: list[float] = []
    for i in range(n):
        cp_s.append(round(cum_s[i * sub], 3))

    def has_kerb(s_val: float, side_name: str) -> bool:
        for k in old.get("kerbs", []):
            if k["side"] in (side_name, "Both") and k["start_s_m"] <= s_val <= k["end_s_m"]:
                return True
        return False

    nodes: list[dict[str, Any]] = []
    for i, cp in enumerate(cps):
        s_val = cp_s[i]
        nodes.append(
            {
                "s": s_val,
                "x": round(float(cp["x"]), 3),
                "y": round(float(cp["elevation"]), 3),
                "z": round(float(-cp["y"]), 3),
                "width_l": round(float(cp["width_left"]), 3),
                "width_r": round(float(cp["width_right"]), 3),
                "banking_rad": 0.0,
                "grip_mul": 1.0,
                "kerb_l": has_kerb(s_val, "Left"),
                "kerb_r": has_kerb(s_val, "Right"),
                "barrier_l": "Armco" if i % 4 != 0 else "Tecpro",
                "barrier_r": "Armco" if i % 4 != 1 else "Tecpro",
                "runoff_l_m": round(float(cp["barrier_offset_left"] - cp["width_left"]), 3),
                "runoff_r_m": round(float(cp["barrier_offset_right"] - cp["width_right"]), 3),
                "puddle_bias": round(0.18 + 0.14 * abs(math.sin(i * 0.6)), 3),
            }
        )

    old_pit = old["pit_lane"]
    pit_pts = [
        {
            "x": round(float(p["x"]), 3),
            "y": round(float(p["elevation"]), 3),
            "z": round(float(-p["y"]), 3),
            "elevation": round(float(p["elevation"]), 3),
        }
        for p in old_pit["pit_lane_points"]
    ]
    pit_boxes = [
        {
            "team_index": int(b["team_id"]),
            "s_m": round(float(b["s_m"]), 3),
            "x": round(float(b["x"]), 3),
            "y": round(float(b["elevation"]), 3),
            "z": round(float(-b["y"]), 3),
            "elevation": round(float(b["elevation"]), 3),
        }
        for b in old_pit["pit_boxes"]
    ]
    pit_lane = {
        "pit_entry_s_m": float(old_pit["pit_entry_s_m"]),
        "pit_exit_s_m": float(old_pit["pit_exit_s_m"]),
        "pit_speed_limit_mps": float(old_pit["pit_speed_limit_mps"]),
        "pit_lane_points": pit_pts,
        "pit_boxes": pit_boxes,
    }
    return nodes, round(total_len, 2), pit_lane, old["drs_zones"]


def _build_procedural_circuit(spec: dict[str, Any]) -> tuple[list[dict[str, Any]], float, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Creates a smooth closed non-self-intersecting F1 circuit with straight pit section."""
    node_count = 72
    target_len = spec["target_len"]
    sign_dir = 1.0 if spec["dir"] == "clockwise" else -1.0
    harmonics = spec["harmonics"]
    is_street = spec["street"]
    elev_amp = 28.0 if spec["slug"] in ("spa", "interlagos", "spielberg", "cota", "suzuka") else (12.0 if not is_street else 4.5)

    # First generate unscaled polar curve with mild harmonics (guaranteed non-self-intersecting!).
    raw_pts: list[tuple[float, float, float]] = []
    for i in range(node_count):
        theta = sign_dir * (2.0 * math.pi * i / node_count)
        r = 1.0
        for amp, freq, phase in harmonics:
            r += amp * math.cos(freq * theta + phase)
        # Keep straightish pit stretch near theta = 0 (index 0..8 and N-8..N)
        x = r * math.cos(theta)
        z = -r * math.sin(theta)
        y = 0.5 * elev_amp * (1.0 - math.cos(theta * 2.0)) + 0.2 * elev_amp * math.sin(theta * 3.0)
        # Smooth near start/finish so pit straight is clean and flat
        d_zero = min(i, node_count - i) / node_count
        if d_zero < 0.08:
            blend = d_zero / 0.08
            y *= blend * blend
            # Flatten x variation slightly near x=r(0)
            x = x * blend + (1.0 + sum(a * math.cos(p) for a, _, p in harmonics)) * (1.0 - blend)
        raw_pts.append((x, y, z))

    # Measure arc length using dense Catmull-Rom interpolation
    def dense_len(pts: list[tuple[float, float, float]]) -> float:
        m = len(pts)
        total = 0.0
        sub = 8
        for i in range(m):
            p0, p1, p2, p3 = pts[(i - 1) % m], pts[i], pts[(i + 1) % m], pts[(i + 2) % m]
            prev = (p1[0], p1[2])
            for k in range(1, sub + 1):
                cur = _catmull_rom_2d((p0[0], p0[2]), (p1[0], p1[2]), (p2[0], p2[2]), (p3[0], p3[2]), k / sub)
                total += math.hypot(cur[0] - prev[0], cur[1] - prev[1])
                prev = cur
        return total

    unit_len = dense_len(raw_pts)
    scale = target_len / max(unit_len, 1e-6)
    scaled = [(p[0] * scale, p[1], p[2] * scale) for p in raw_pts]

    # Exact arc-length s at each control node
    sub = 12
    cum_s = [0.0]
    total_len = 0.0
    m = len(scaled)
    for i in range(m):
        p0, p1, p2, p3 = scaled[(i - 1) % m], scaled[i], scaled[(i + 1) % m], scaled[(i + 2) % m]
        prev = (p1[0], p1[2])
        for k in range(1, sub + 1):
            cur = _catmull_rom_2d((p0[0], p0[2]), (p1[0], p1[2]), (p2[0], p2[2]), (p3[0], p3[2]), k / sub)
            total_len += math.hypot(cur[0] - prev[0], cur[1] - prev[1])
            prev = cur
        if i + 1 < m:
            cum_s.append(total_len)

    base_half_w = 5.6 if spec["slug"] == "monaco" else (6.4 if is_street else 6.8)
    barrier_kind = "Concrete" if is_street else ("Tecpro" if spec["biome"] == "modern_stadium" else "Armco")
    runoff_base = 3.2 if is_street else 10.5

    nodes: list[dict[str, Any]] = []
    for i, (x, y, z) in enumerate(scaled):
        nxt = scaled[(i + 1) % m]
        prv = scaled[(i - 1) % m]
        dx1, dz1 = x - prv[0], z - prv[2]
        dx2, dz2 = nxt[0] - x, nxt[2] - z
        cross = dx1 * dz2 - dz1 * dx2
        dot = dx1 * dx2 + dz1 * dz2
        turn = math.atan2(cross, dot)
        is_corner = abs(turn) > 0.14
        is_banked = spec["slug"] == "zandvoort" and is_corner
        nodes.append(
            {
                "s": round(cum_s[i], 3),
                "x": round(x, 3),
                "y": round(y, 3),
                "z": round(z, 3),
                "width_l": round(base_half_w, 3),
                "width_r": round(base_half_w, 3),
                "banking_rad": round(0.18 * (1.0 if turn > 0 else -1.0), 3) if is_banked else 0.0,
                "grip_mul": round(0.96 if is_street else 1.0, 3),
                "kerb_l": is_corner and turn < 0,
                "kerb_r": is_corner and turn > 0,
                "barrier_l": "Tecpro" if is_corner and not is_street else barrier_kind,
                "barrier_r": "Tecpro" if is_corner and not is_street else barrier_kind,
                "runoff_l_m": round(runoff_base + (4.0 if is_corner and not is_street else 0.0), 3),
                "runoff_r_m": round(runoff_base + (4.0 if is_corner and not is_street else 0.0), 3),
                "puddle_bias": round(0.15 + 0.35 * (0.5 + 0.5 * math.sin(i * 0.43 + spec["round"])), 3),
            }
        )

    # Helper to sample node frame at s
    def sample_frame(s_query: float) -> tuple[float, float, float, float, float, float, float]:
        sq = s_query % total_len
        idx = 0
        for k in range(m):
            if cum_s[k] <= sq:
                idx = k
        nxt_i = (idx + 1) % m
        s0 = cum_s[idx]
        s1 = total_len if nxt_i == 0 else cum_s[nxt_i]
        t = max(0.0, min(1.0, (sq - s0) / max(s1 - s0, 1e-6)))
        a, b = scaled[idx], scaled[nxt_i]
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        pz = a[2] + (b[2] - a[2]) * t
        # Forward tangent in Bevy Y-Up (x, z) -> sim-core 2D (x, -z)
        tx = b[0] - a[0]
        tz = b[2] - a[2]
        ln = max(math.hypot(tx, tz), 1e-6)
        tx, tz = tx / ln, tz / ln
        # Right normal in sim 2D (x, y_sim=-z): sim_t = (tx, -tz), sim_n = (-tz, -tx) -> bevy_n = (-tz, tx)
        nx, nz = -tz, tx
        return px, py, pz, tx, tz, nx, nz

    # Place straight pit lane offset laterally (+10.5 m from centerline along S/F wrap)
    # Using s in [total_len - 260, +240]
    pit_offset = base_half_w + 5.0
    pit_entry_s = round(total_len - 290.0, 2)
    pit_exit_s = 250.0
    pit_box_s_list = [(total_len - 180.0 + t * 32.0) % total_len for t in range(10)]
    pit_lane_points = []
    for k in range(11):
        s_pt = (pit_entry_s + (k / 10.0) * 540.0) % total_len
        off = pit_offset if (1 <= k <= 9) else (pit_offset * 0.65)
        px, py, pz, _tx, _tz, nx, nz = sample_frame(s_pt)
        pit_lane_points.append(
            {
                "x": round(px + nx * off, 3),
                "y": round(py, 3),
                "z": round(pz + nz * off, 3),
                "elevation": round(py, 3),
            }
        )
    pit_boxes = []
    for t in range(10):
        s_b = pit_box_s_list[t]
        px, py, pz, _tx, _tz, nx, nz = sample_frame(s_b)
        pit_boxes.append(
            {
                "team_index": t,
                "s_m": round(s_b, 3),
                "x": round(px + nx * pit_offset, 3),
                "y": round(py, 3),
                "z": round(pz + nz * pit_offset, 3),
                "elevation": round(py, 3),
            }
        )
    pit_lane = {
        "pit_entry_s_m": pit_entry_s,
        "pit_exit_s_m": pit_exit_s,
        "pit_speed_limit_mps": 16.667 if spec["slug"] in ("monaco", "singapore") else 22.222,
        "pit_lane_points": pit_lane_points,
        "pit_boxes": pit_boxes,
    }

    # 20 non-overlapping staggered grid slots placed cleanly before S/F line
    grid_slots = []
    for pos in range(1, 21):
        s_slot = round((total_len - 18.0 - (pos - 1) * 8.0) % total_len, 3)
        lat = -2.2 if pos % 2 == 1 else 2.2
        grid_slots.append({"position": pos, "s_m": s_slot, "lateral_offset_m": lat})

    # Two DRS zones including wrap-around main straight
    drs_zones = [
        {
            "detection_s_m": round(total_len * 0.86, 2),
            "activation_start_s_m": round(total_len * 0.94, 2),
            "activation_end_s_m": round(total_len * 0.08, 2),
        },
        {
            "detection_s_m": round(total_len * 0.44, 2),
            "activation_start_s_m": round(total_len * 0.50, 2),
            "activation_end_s_m": round(total_len * 0.62, 2),
        },
    ]

    return nodes, round(total_len, 2), pit_lane, drs_zones, grid_slots


def build_all() -> None:
    TRACKS_DIR.mkdir(parents=True, exist_ok=True)
    calendar_rounds: list[dict[str, Any]] = []

    for spec in CIRCUITS:
        slug = spec["slug"]
        if slug == "monza":
            old_monza = json.loads((TRACKS_DIR / "monza.json").read_text(encoding="utf-8"))
            nodes, lap_len, pit_lane, drs_zones = _build_monza_nodes()
            grid_slots = old_monza.get("grid_slots") or old_monza["starting_grid"]["slots"]
            kerbs = old_monza.get("kerbs", [])
            gravel_traps = old_monza.get("gravel_traps", [])
        else:
            nodes, lap_len, pit_lane, drs_zones, grid_slots = _build_procedural_circuit(spec)
            kerbs = []
            gravel_traps = []

        # Three contiguous sectors closing 0.0..lap_len with zero gap
        s1 = round(lap_len / 3.0, 2)
        s2 = round(2.0 * lap_len / 3.0, 2)
        sectors = [
            {"sector": 1, "start_s": 0.0, "end_s": s1},
            {"sector": 2, "start_s": s1, "end_s": s2},
            {"sector": 3, "start_s": s2, "end_s": round(lap_len, 2)},
        ]

        # 12 marshal posts safely outside asphalt width
        marshal_posts = []
        for idx in range(12):
            s_post = round((idx + 0.5) * (lap_len / 12.0), 2)
            node_near = min(nodes, key=lambda nd: abs(nd["s"] - s_post))
            side = "Right" if idx % 2 == 0 else "Left"
            base_w = node_near["width_r"] if side == "Right" else node_near["width_l"]
            marshal_posts.append(
                {
                    "post_id": idx,
                    "s_m": s_post,
                    "side": side,
                    "offset_m": round(base_w + 3.2, 2),
                    "sector": 1 if s_post < s1 else (2 if s_post < s2 else 3),
                }
            )

        corners = [
            {
                "name": f"T{c + 1}",
                "s_apex": round((c + 0.7) * (lap_len / 10.0), 2),
                "kind": ["HeavyBraking", "HighSpeed", "Hairpin", "Chicane", "Sweep"][c % 5],
                "camera_fov_hint": [28.0, 34.0, 26.0, 30.0, 36.0][c % 5],
            }
            for c in range(10)
        ]

        env = lighting_params(spec["light"], spec["biome"])
        env["biome_id"] = spec["biome"]
        env["lighting_profile"] = spec["light"]
        env["sector_chunk_length_m"] = 200.0

        track_doc: dict[str, Any] = {
            "schema_version": 2,
            "name": spec["name"],
            "pit_loss_sec": spec["pit_loss"],
            "wear_severity": spec["wear"],
            "overtaking_difficulty": spec["ovt"],
            "meta": {
                "slug": slug,
                "official_name": spec["name"],
                "name_key": f"track.name_{slug}",
                "country_code": spec["cc"],
                "direction": spec["dir"],
                "lap_length_m": round(lap_len, 2),
                "full_race_laps": spec["laps"],
                "altitude_m": spec["alt"],
                "is_street_circuit": spec["street"],
            },
            "environment": env,
            "climate_profile": {
                "calendar_month": spec["month"],
                "season_round": spec["round"],
                "climate_zone": spec["czone"],
                "session_time": "Night" if spec["light"] == "night" else ("Twilight" if spec["light"] == "twilight_to_night" else "Afternoon"),
                "full_race_laps": spec["laps"],
                "ambient_temp_range_c": spec["amb"],
                "solar_heating_delta_c": spec["sol"],
                "prob_dry_stable": spec["probs"][0],
                "prob_dry_to_wet": spec["probs"][1],
                "prob_wet_to_dry": spec["probs"][2],
                "prob_changeable": spec["probs"][3],
            },
            "race_parameters": {
                "pit_loss_sec": spec["pit_loss"],
                "pit_speed_limit_kph": 60.0 if slug in ("monaco", "singapore") else 80.0,
                "wear_severity": spec["wear"],
                "abrasion_level": spec["abr"],
                "brake_severity": spec["brk"],
                "overtaking_difficulty": spec["ovt"],
                "safety_car_prob": spec["sc"],
                "tyre_stress_mul": spec["ts"],
            },
            "spline": {
                "resample_spacing_m": 4.0,
                "closed": True,
                "control_nodes": nodes,
            },
            "sector_splits_m": [s1, s2],
            "drs_zones": drs_zones,
            "pit_lane": pit_lane,
            "starting_grid": {
                "slot_count": 20,
                "slots": grid_slots,
            },
            "marshal_posts": marshal_posts,
            "broadcast_metadata": {
                "speed_trap_s": round(lap_len * 0.14, 2),
                "sectors": sectors,
                "corners": corners,
            },
            "kerbs": kerbs,
            "gravel_traps": gravel_traps,
        }

        out_path = TRACKS_DIR / f"{slug}.json"
        out_path.write_text(json.dumps(track_doc, indent=2), encoding="utf-8")

        calendar_rounds.append(
            {
                "round": spec["round"],
                "slug": slug,
                "gp_name_key": f"calendar.gp_{slug}",
                "country_code": spec["cc"],
                "track_file": f"tracks/{slug}.json",
                "glb_file": f"models/3d/track_{slug}.glb",
                "biome_id": spec["biome"],
                "lighting_profile": spec["light"],
                "lap_presets": {
                    "laps5": 5,
                    "laps7": 7,
                    "laps10": 10,
                    "laps15": 15,
                    "full": spec["laps"],
                },
            }
        )

    calendar_doc = {
        "schema_version": 1,
        "points_table": POINTS_TABLE,
        "fastest_lap_bonus": 1,
        "rounds": calendar_rounds,
    }
    CALENDAR_PATH.write_text(json.dumps(calendar_doc, indent=2), encoding="utf-8")
    print(f"[generate_tracks_v2] Generated {CALENDAR_PATH} and {len(calendar_rounds)} track JSONs.")


if __name__ == "__main__":
    build_all()
