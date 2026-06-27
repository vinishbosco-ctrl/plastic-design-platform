"""
recommender.py
--------------
Recommendation engine for the AI-Assisted Plastic Design Platform.

Given a material's predicted properties, this module:
  1. Ranks it against all known plastic types
  2. Finds the most similar but more sustainable alternatives
  3. Identifies strengths and weaknesses
  4. Suggests formulation improvements
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE = Path(__file__).parent.parent

# ── Reference library of known plastics ───────────────────────────────────────
# These are approximate literature values used for comparison.
PLASTIC_LIBRARY = {
    "PET": {
        "full_name": "Polyethylene Terephthalate",
        "sustainability_score": 28,
        "biodegradability": 0.03,
        "tensile_strength_mpa": 55,
        "density_g_cm3": 1.38,
        "glass_transition_c": 75,
        "melting_point_c": 255,
        "env_impact_score": 7.2,
        "bio_based": False,
        "recyclable": True,
        "tags": ["packaging", "bottles", "textiles"],
        "notes": "Widely recycled; long ocean persistence; microplastic concern.",
    },
    "HDPE": {
        "full_name": "High-Density Polyethylene",
        "sustainability_score": 32,
        "biodegradability": 0.02,
        "tensile_strength_mpa": 30,
        "density_g_cm3": 0.95,
        "glass_transition_c": -100,
        "melting_point_c": 135,
        "env_impact_score": 6.5,
        "bio_based": False,
        "recyclable": True,
        "tags": ["containers", "pipes", "bottles"],
        "notes": "Good recyclability. Low density. Not biodegradable.",
    },
    "PVC": {
        "full_name": "Polyvinyl Chloride",
        "sustainability_score": 12,
        "biodegradability": 0.01,
        "tensile_strength_mpa": 45,
        "density_g_cm3": 1.38,
        "glass_transition_c": 82,
        "melting_point_c": 185,
        "env_impact_score": 9.1,
        "bio_based": False,
        "recyclable": False,
        "tags": ["pipes", "flooring", "medical"],
        "notes": "Chlorine content makes recycling and disposal difficult. Releases dioxins when burned.",
    },
    "PP": {
        "full_name": "Polypropylene",
        "sustainability_score": 30,
        "biodegradability": 0.02,
        "tensile_strength_mpa": 35,
        "density_g_cm3": 0.91,
        "glass_transition_c": -10,
        "melting_point_c": 165,
        "env_impact_score": 6.8,
        "bio_based": False,
        "recyclable": True,
        "tags": ["food containers", "automotive", "packaging"],
        "notes": "Lightest commodity plastic. Good fatigue resistance.",
    },
    "PS": {
        "full_name": "Polystyrene",
        "sustainability_score": 10,
        "biodegradability": 0.01,
        "tensile_strength_mpa": 40,
        "density_g_cm3": 1.05,
        "glass_transition_c": 100,
        "melting_point_c": 240,
        "env_impact_score": 8.5,
        "bio_based": False,
        "recyclable": False,
        "tags": ["foam packaging", "disposables", "insulation"],
        "notes": "Foam form is extremely problematic for marine ecosystems. Low recycling rates.",
    },
    "PC": {
        "full_name": "Polycarbonate",
        "sustainability_score": 18,
        "biodegradability": 0.01,
        "tensile_strength_mpa": 65,
        "density_g_cm3": 1.20,
        "glass_transition_c": 147,
        "melting_point_c": 267,
        "env_impact_score": 8.0,
        "bio_based": False,
        "recyclable": False,
        "tags": ["electronics", "optical", "safety glass"],
        "notes": "Historical BPA concerns. High-performance but difficult end-of-life.",
    },
    "PLA": {
        "full_name": "Polylactic Acid",
        "sustainability_score": 68,
        "biodegradability": 0.72,
        "tensile_strength_mpa": 50,
        "density_g_cm3": 1.24,
        "glass_transition_c": 58,
        "melting_point_c": 175,
        "env_impact_score": 3.5,
        "bio_based": True,
        "recyclable": False,
        "tags": ["packaging", "3D printing", "medical"],
        "notes": "Compostable in industrial facilities. Low Tg limits hot-fill applications.",
    },
    "PHA": {
        "full_name": "Polyhydroxyalkanoate",
        "sustainability_score": 85,
        "biodegradability": 0.91,
        "tensile_strength_mpa": 25,
        "density_g_cm3": 1.25,
        "glass_transition_c": 5,
        "melting_point_c": 170,
        "env_impact_score": 2.1,
        "bio_based": True,
        "recyclable": False,
        "tags": ["medical", "packaging", "agriculture"],
        "notes": "Biodegrades in soil AND marine environments. Currently expensive to produce.",
    },
    "PBS": {
        "full_name": "Polybutylene Succinate",
        "sustainability_score": 72,
        "biodegradability": 0.78,
        "tensile_strength_mpa": 34,
        "density_g_cm3": 1.26,
        "glass_transition_c": -32,
        "melting_point_c": 115,
        "env_impact_score": 3.0,
        "bio_based": True,
        "recyclable": False,
        "tags": ["packaging", "agriculture", "disposables"],
        "notes": "Good flexibility. Can be blended with PLA to improve toughness.",
    },
    "TPS": {
        "full_name": "Thermoplastic Starch",
        "sustainability_score": 78,
        "biodegradability": 0.88,
        "tensile_strength_mpa": 8,
        "density_g_cm3": 1.30,
        "glass_transition_c": -20,
        "melting_point_c": 130,
        "env_impact_score": 1.8,
        "bio_based": True,
        "recyclable": False,
        "tags": ["packaging", "agriculture", "food service"],
        "notes": "Very low cost. Water sensitivity is a key limitation.",
    },
}


# ═════════════════════════════════════════════════════════════════════════════
# RECOMMENDATION ENGINE
# ═════════════════════════════════════════════════════════════════════════════

class PlasticRecommender:
    """
    Given a set of predicted properties for a material,
    produce ranked alternative recommendations and improvement suggestions.
    """

    def __init__(self):
        self.library = PLASTIC_LIBRARY
        self.df = pd.DataFrame(self.library).T

    def _similarity_score(self, pred: dict, candidate: dict) -> float:
        """
        Compute a property-space similarity between predicted material
        and a candidate from the library.
        Lower = more similar.
        """
        keys = ["tensile_strength_mpa", "density_g_cm3", "glass_transition_c"]
        diffs = []
        norms = {"tensile_strength_mpa": 200, "density_g_cm3": 0.7, "glass_transition_c": 260}
        for k in keys:
            if k in pred and k in candidate:
                d = abs(pred[k] - candidate[k]) / norms[k]
                diffs.append(d)
        return float(np.mean(diffs)) if diffs else 1.0

    def rank_alternatives(
        self,
        predicted: dict,
        top_n: int = 5,
        min_sustainability_gain: float = 0.0,
    ) -> list[dict]:
        """
        Find plastics from the library that are more sustainable than the
        predicted material and as similar as possible in key properties.

        Returns a ranked list of alternatives with scores and explanations.
        """
        target_sus = predicted.get("sustainability_score", 50)
        results = []

        for name, props in self.library.items():
            sus_gain = props["sustainability_score"] - target_sus
            if sus_gain < min_sustainability_gain:
                continue

            sim = self._similarity_score(predicted, props)
            score = sus_gain * 0.6 - sim * 0.4 * 100  # weighted composite

            strengths, weaknesses = self._compare_properties(predicted, props)

            results.append({
                "name": name,
                "full_name": props["full_name"],
                "sustainability_score": props["sustainability_score"],
                "sustainability_gain": round(sus_gain, 1),
                "biodegradability": props["biodegradability"],
                "bio_based": props["bio_based"],
                "recyclable": props["recyclable"],
                "env_impact_score": props["env_impact_score"],
                "similarity": round(1 - min(sim, 1), 2),  # 0–1, higher=more similar
                "composite_score": round(score, 2),
                "strengths_over_input": strengths,
                "weaknesses_vs_input": weaknesses,
                "notes": props["notes"],
                "tags": props["tags"],
            })

        results.sort(key=lambda x: x["composite_score"], reverse=True)
        return results[:top_n]

    def _compare_properties(self, pred: dict, candidate: dict) -> tuple[list, list]:
        """Return lists of strengths and weaknesses of candidate vs pred."""
        strengths, weaknesses = [], []

        comparisons = [
            ("sustainability_score", "Sustainability score",   True,  5),
            ("biodegradability",     "Biodegradability",       True,  0.1),
            ("env_impact_score",     "Environmental impact",   False, 1.0),
            ("tensile_strength_mpa", "Tensile strength",       True,  10),
        ]

        labels = {
            "sustainability_score": ("higher", "lower"),
            "biodegradability":     ("higher", "lower"),
            "env_impact_score":     ("lower",  "higher"),
            "tensile_strength_mpa": ("stronger", "weaker"),
        }

        for key, label, higher_better, threshold in comparisons:
            if key not in pred or key not in candidate:
                continue
            delta = candidate[key] - pred[key]
            hi_lbl, lo_lbl = labels[key]
            if abs(delta) < threshold:
                continue
            if (delta > 0 and higher_better) or (delta < 0 and not higher_better):
                strengths.append(f"{label} is {hi_lbl if higher_better else lo_lbl} (+{abs(delta):.1f})")
            else:
                weaknesses.append(f"{label} is {lo_lbl if higher_better else hi_lbl} (-{abs(delta):.1f})")

        return strengths, weaknesses

    def suggest_improvements(self, predicted: dict, features: dict) -> list[str]:
        """
        Based on the input features, suggest specific formulation changes
        that would improve sustainability.
        """
        tips = []

        if not features.get("bio_based", False):
            tips.append("🌿 Switch to bio-based feedstocks (PLA, PHA, PBS) — this single change is the largest lever for sustainability improvement.")

        if features.get("additive_plasticizer", 0) > 0.2:
            tips.append("⚗️ Reduce plasticizer content below 20%. High plasticizer loading increases leaching risk and hurts biodegradability.")

        if features.get("aromatic_rings", 0) >= 2:
            tips.append("🔬 Consider replacing aromatic monomers with aliphatic alternatives to improve biodegradability.")

        if features.get("crystallinity", 0) > 0.7:
            tips.append("❄️ Very high crystallinity reduces biodegradability. Consider blending with an amorphous bio-based polymer.")

        if features.get("cross_link", 0) == 1:
            tips.append("🔗 Cross-linking significantly impedes biodegradation and recycling. Explore reversible cross-linking or eliminate it.")

        if features.get("additive_filler", 0) > 0.15:
            tips.append("🪨 High filler content (>15%) complicates recycling. Consider natural fillers like cellulose or starch.")

        if not tips:
            tips.append("✅ This formulation already exhibits good sustainability characteristics. Consider replacing remaining fossil-based components.")

        return tips

    def sustainability_tier(self, score: float) -> dict:
        """Return a tier label and color for a sustainability score."""
        if score >= 70:
            return {"tier": "Excellent", "color": "#27AE60", "icon": "🌱"}
        elif score >= 50:
            return {"tier": "Good",      "color": "#2ECC71", "icon": "♻️"}
        elif score >= 30:
            return {"tier": "Fair",      "color": "#F39C12", "icon": "⚠️"}
        else:
            return {"tier": "Poor",      "color": "#E74C3C", "icon": "❌"}

    def full_analysis(self, predicted: dict, features: dict) -> dict:
        """Run a complete analysis and return a structured report."""
        alternatives = self.rank_alternatives(predicted, top_n=5, min_sustainability_gain=5)
        improvements = self.suggest_improvements(predicted, features)
        tier = self.sustainability_tier(predicted.get("sustainability_score", 0))

        # Find worst and best properties
        strengths = []
        weaknesses = []

        if predicted.get("biodegradability", 0) > 0.6:
            strengths.append("High biodegradability")
        else:
            weaknesses.append("Low biodegradability")

        if predicted.get("sustainability_score", 0) > 60:
            strengths.append("Strong sustainability profile")

        if predicted.get("tensile_strength_mpa", 0) > 50:
            strengths.append("Good mechanical strength")

        if predicted.get("env_impact_score", 10) > 7:
            weaknesses.append("High environmental impact score")

        if features.get("bio_based", 0):
            strengths.append("Bio-based feedstock ✓")
        else:
            weaknesses.append("Fossil-based feedstock")

        return {
            "sustainability_tier": tier,
            "material_strengths":  strengths,
            "material_weaknesses": weaknesses,
            "improvement_tips":    improvements,
            "alternatives":        alternatives,
        }


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rec = PlasticRecommender()

    test_predicted = {
        "tensile_strength_mpa": 42,
        "density_g_cm3": 1.35,
        "glass_transition_c": 78,
        "sustainability_score": 25,
        "biodegradability": 0.04,
        "env_impact_score": 7.8,
    }
    test_features = {
        "bio_based": 0,
        "crystallinity": 0.35,
        "aromatic_rings": 1,
        "cross_link": 0,
        "additive_plasticizer": 0.0,
        "additive_filler": 0.1,
    }

    result = rec.full_analysis(test_predicted, test_features)
    print(json.dumps(result, indent=2, default=str))
