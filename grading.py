from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ----------------------------- Data structures ------------------------------

@dataclass
class SideReport:
    centering: float
    corners: float
    edges: float
    surface: float
    overall: float
    centering_details: Dict[str, Any] = field(default_factory=dict)
    issues: List[str] = field(default_factory=list)


@dataclass
class CardReport:
    # Combined (whole-card)
    centering: float
    corners: float
    edges: float
    surface: float
    overall: float
    estimated_psa: str
    estimated_bgs: str
    issues: List[str]
    # Optional detail for UI/debug
    front: Optional[SideReport] = None
    back: Optional[SideReport] = None


# ----------------------------- Core CV grader --------------------------------

class CardGrader:
    """
    Deterministic computer-vision grader.
    No randomness. Same image -> same scores.
    """

    # weights (keep stable for consistency)
    W_CENTERING = 0.20
    W_CORNERS   = 0.35
    W_EDGES     = 0.25
    W_SURFACE   = 0.20

    def load_image_path(self, image_path: str) -> np.ndarray:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        return img

    # -------------------- detection / normalization --------------------

    def detect_card_borders(self, img: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Basic border detection: finds largest contour box.
        (Works decently if the card fills most of the frame.)
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        card_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(card_contour)

        # sanity check: reject tiny detections
        if w * h < 0.10 * (img.shape[0] * img.shape[1]):
            return None

        return x, y, w, h

    def crop_to_card(self, img: np.ndarray, bounds) -> np.ndarray:
        if bounds is None:
            return img
        x, y, w, h = bounds
        return img[y:y+h, x:x+w]

    # -------------------- scoring helpers --------------------

    def overall_from_scores(self, c: float, co: float, e: float, s: float) -> float:
        overall = (
            c  * self.W_CENTERING +
            co * self.W_CORNERS +
            e  * self.W_EDGES +
            s  * self.W_SURFACE
        )
        return round(float(overall), 1)

    # -------------------- Centering --------------------

    def analyze_centering(self, img: np.ndarray, bounds) -> Tuple[float, Dict[str, Any]]:
        if bounds is None:
            return 5.0, {}

        x, y, w, h = bounds
        img_h, img_w = img.shape[:2]

        left = x
        right = img_w - (x + w)
        top = y
        bottom = img_h - (y + h)

        lr_ratio_val = (min(left, right) / max(left, right)) if max(left, right) > 0 else 1.0
        tb_ratio_val = (min(top, bottom) / max(top, bottom)) if max(top, bottom) > 0 else 1.0
        avg = (lr_ratio_val + tb_ratio_val) / 2

        details = {
            "left_border_px": int(left),
            "right_border_px": int(right),
            "top_border_px": int(top),
            "bottom_border_px": int(bottom),
            "lr_ratio": f"{left}:{right}",
            "tb_ratio": f"{top}:{bottom}",
            "lr_ratio_value": float(lr_ratio_val),
            "tb_ratio_value": float(tb_ratio_val),
        }

        # heuristic mapping (stable)
        if avg >= 0.90: score = 10.0
        elif avg >= 0.80: score = 9.0
        elif avg >= 0.70: score = 8.0
        elif avg >= 0.60: score = 7.0
        elif avg >= 0.50: score = 6.0
        elif avg >= 0.40: score = 5.0
        else: score = 4.0

        return score, details

    # -------------------- Corners --------------------

    def analyze_corners(self, img: np.ndarray, bounds) -> float:
        if bounds is None:
            return 5.0

        x, y, w, h = bounds
        corner_size = max(min(w, h) // 10, 10)

        corners = [
            img[y : y + corner_size, x : x + corner_size],
            img[y : y + corner_size, x + w - corner_size : x + w],
            img[y + h - corner_size : y + h, x : x + corner_size],
            img[y + h - corner_size : y + h, x + w - corner_size : x + w],
        ]

        scores = []
        for region in corners:
            if region.size == 0:
                continue
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            detected = cv2.Canny(gray, 30, 100)
            edge_density = float(np.sum(detected > 0) / detected.size)
            std_dev = float(np.std(gray))

            # stable thresholds
            if edge_density < 0.07 and std_dev < 30: score = 10.0
            elif edge_density < 0.10 and std_dev < 40: score = 9.0
            elif edge_density < 0.14 and std_dev < 55: score = 7.5
            elif edge_density < 0.18 and std_dev < 70: score = 6.0
            else: score = 4.0

            scores.append(score)

        return round(float(np.mean(scores)) if scores else 5.0, 1)

    # -------------------- Edges --------------------

    def analyze_edges(self, img: np.ndarray, bounds) -> float:
        if bounds is None:
            return 5.0

        x, y, w, h = bounds
        edge_thickness = max(min(w, h) // 40, 5)

        # 4 edge strips
        top    = img[y : y + edge_thickness, x : x + w]
        bottom = img[y + h - edge_thickness : y + h, x : x + w]
        left   = img[y : y + h, x : x + edge_thickness]
        right  = img[y : y + h, x + w - edge_thickness : x + w]

        strips = [top, bottom, left, right]
        edge_scores = []
        for strip in strips:
            if strip.size == 0:
                continue
            gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
            detected = cv2.Canny(gray, 40, 120)
            roughness = float(np.sum(detected > 0) / detected.size)

            if roughness < 0.06: score = 10.0
            elif roughness < 0.10: score = 9.0
            elif roughness < 0.14: score = 7.5
            elif roughness < 0.18: score = 6.0
            else: score = 4.0

            edge_scores.append(score)

        return round(float(np.mean(edge_scores)) if edge_scores else 5.0, 1)

    # -------------------- Surface --------------------

    def analyze_surface(self, img: np.ndarray, bounds) -> float:
        if bounds is None:
            return 5.0

        # center crop of card area (avoid borders)
        x, y, w, h = bounds
        pad_x = int(w * 0.10)
        pad_y = int(h * 0.10)
        x2 = x + pad_x
        y2 = y + pad_y
        w2 = max(w - 2 * pad_x, 1)
        h2 = max(h - 2 * pad_y, 1)

        surface = img[y2 : y2 + h2, x2 : x2 + w2]
        if surface.size == 0:
            return 5.0

        gray = cv2.cvtColor(surface, cv2.COLOR_BGR2GRAY)

        # scratch-like edges + local variance as proxy for print lines/blemishes
        scratch_edges = cv2.Canny(gray, 100, 200)
        scratch_den = float(np.sum(scratch_edges > 0) / scratch_edges.size)
        local_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if scratch_den < 0.03 and local_var < 500: score = 10.0
        elif scratch_den < 0.06 and local_var < 800: score = 9.0
        elif scratch_den < 0.10 and local_var < 1200: score = 7.5
        elif scratch_den < 0.15 and local_var < 1500: score = 6.0
        else: score = 4.0

        return float(score)

    # -------------------- Policy mapping --------------------

    def estimate_psa(self, score: float) -> str:
        if score >= 9.5:   return "PSA 10 — Gem Mint"
        elif score >= 8.5: return "PSA 9  — Mint"
        elif score >= 7.5: return "PSA 8  — Near Mint-Mint"
        elif score >= 6.5: return "PSA 7  — Near Mint"
        elif score >= 5.5: return "PSA 6  — Excellent-Mint"
        elif score >= 4.5: return "PSA 5  — Excellent"
        elif score >= 3.5: return "PSA 4  — Very Good-Excellent"
        elif score >= 2.5: return "PSA 3  — Very Good"
        elif score >= 1.5: return "PSA 2  — Good"
        else:              return "PSA 1  — Poor"

    def estimate_bgs(self, score: float) -> str:
        if score >= 9.5:   return "BGS 10  — Pristine"
        elif score >= 9.0: return "BGS 9.5 — Gem Mint"
        elif score >= 8.5: return "BGS 9   — Mint"
        elif score >= 8.0: return "BGS 8.5 — Near Mint-Mint+"
        elif score >= 7.5: return "BGS 8   — Near Mint-Mint"
        elif score >= 6.5: return "BGS 7   — Near Mint"
        elif score >= 5.5: return "BGS 6   — Excellent-Mint"
        else:              return "BGS 5 or below"

    def issues_for_side(self, centering, corners, edges, surface, centering_details) -> List[str]:
        issues = []
        if centering < 8.0:
            lr = centering_details.get("lr_ratio", "N/A")
            tb = centering_details.get("tb_ratio", "N/A")
            issues.append(f"⚠️  Centering off — L/R: {lr} | T/B: {tb}")
        if corners < 8.0:
            issues.append(f"⚠️  Corner wear detected (score: {corners}/10)")
        if edges < 8.0:
            issues.append(f"⚠️  Edge roughness or chipping (score: {edges}/10)")
        if surface < 8.0:
            issues.append(f"⚠️  Surface defects — possible scratches/blemishes (score: {surface}/10)")
        if not issues:
            issues.append("✅  No major issues detected — strong candidate for high grade!")
        return issues

    # -------------------- Public API --------------------

    def grade_one_side(self, image_path: str) -> SideReport:
        img = self.load_image_path(image_path)
        bounds = self.detect_card_borders(img)

        centering, centering_details = self.analyze_centering(img, bounds)
        corners = self.analyze_corners(img, bounds)
        edges = self.analyze_edges(img, bounds)
        surface = self.analyze_surface(img, bounds)
        overall = self.overall_from_scores(centering, corners, edges, surface)

        issues = self.issues_for_side(centering, corners, edges, surface, centering_details)

        return SideReport(
            centering=round(centering, 1),
            corners=round(corners, 1),
            edges=round(edges, 1),
            surface=round(surface, 1),
            overall=overall,
            centering_details=centering_details,
            issues=issues,
        )


# ----------------------------- Hybrid ML hook --------------------------------

def try_ml_calibration(features: Dict[str, float]) -> Optional[Dict[str, float]]:
    """
    Hybrid hook:
    - If you later drop in a trained model file (e.g., model.onnx),
      you can load it here and output calibrated category/overall scores.
    - Return None if no model is available.
    """
    model_path = os.path.join(os.getcwd(), "model.onnx")
    if not os.path.exists(model_path):
        return None

    # Placeholder: we are not shipping a model yet.
    # When you have one, you’d use onnxruntime here to predict adjustments.
    return None


# ----------------------------- Whole-card entry -------------------------------

def grade_card_pair(front_path: str, back_path: str, method: str = "min", details: bool = False) -> Dict[str, Any]:
    """
    method:
      - "min": conservative per-category (worst side wins)
      - "avg": average front/back per-category
    """
    grader = CardGrader()
    front = grader.grade_one_side(front_path)
    back = grader.grade_one_side(back_path)

    if method not in ("min", "avg"):
        method = "min"

    if method == "min":
        c  = min(front.centering, back.centering)
        co = min(front.corners, back.corners)
        e  = min(front.edges, back.edges)
        s  = min(front.surface, back.surface)
    else:
        c  = (front.centering + back.centering) / 2
        co = (front.corners + back.corners) / 2
        e  = (front.edges + back.edges) / 2
        s  = (front.surface + back.surface) / 2

    c, co, e, s = round(c, 1), round(co, 1), round(e, 1), round(s, 1)
    overall = grader.overall_from_scores(c, co, e, s)

    # Hybrid calibration (optional)
    calibrated = try_ml_calibration({"centering": c, "corners": co, "edges": e, "surface": s, "overall": overall})
    if calibrated:
        c = calibrated.get("centering", c)
        co = calibrated.get("corners", co)
        e = calibrated.get("edges", e)
        s = calibrated.get("surface", s)
        overall = calibrated.get("overall", overall)

    psa = grader.estimate_psa(overall)
    bgs = grader.estimate_bgs(overall)

    # Merge “⚠️” issues with side labels
    issues = []
    for side_name, rep in (("Front", front), ("Back", back)):
        for msg in rep.issues:
            if msg.startswith("⚠️"):
                issues.append(f"⚠️  ({side_name}) {msg.replace('⚠️', '', 1).strip()}")
    if not issues:
        issues = ["✅  No major issues detected on either side — strong candidate for high grade!"]

    out = {
        "overall_grade": overall,
        "estimated_psa_grade": psa,
        "estimated_bgs_grade": bgs,
    }

    if details:
        out["combined"] = {"centering": c, "corners": co, "edges": e, "surface": s}
        out["front"] = front.__dict__
        out["back"] = back.__dict__

    return out