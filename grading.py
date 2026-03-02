import cv2
import numpy as np


# ---------- BASIC CARD GRADER CLASS ----------
class CardGrader:

    def grade_card(self, image_path):
        img = cv2.imread(image_path)

        if img is None:
            raise ValueError("Could not read image")

        # Simple demo scoring logic (replace with your real one if desired)
        height, width = img.shape[:2]

        centering = self.fake_centering(width, height)
        corners = self.fake_score()
        edges = self.fake_score()
        surface = self.fake_score()

        overall = round(
            centering * 0.20 +
            corners   * 0.35 +
            edges     * 0.25 +
            surface   * 0.20,
            1
        )

        return {
            "centering": centering,
            "corners": corners,
            "edges": edges,
            "surface": surface,
            "overall": overall
        }

    def fake_centering(self, w, h):
        ratio = min(w, h) / max(w, h)
        return round(5 + (ratio * 5), 1)

    def fake_score(self):
        return round(np.random.uniform(6.5, 9.5), 1)

    def estimate_psa(self, overall):
        return f"PSA {int(round(overall))}"

    def estimate_bgs(self, overall):
        return f"BGS {int(round(overall))}"


# ---------- COMBINE FRONT + BACK ----------
def grade_card_pair(front_path, back_path):
    grader = CardGrader()

    front = grader.grade_card(front_path)
    back = grader.grade_card(back_path)

    centering = min(front["centering"], back["centering"])
    corners = min(front["corners"], back["corners"])
    edges = min(front["edges"], back["edges"])
    surface = min(front["surface"], back["surface"])

    overall = round(
        centering * 0.20 +
        corners   * 0.35 +
        edges     * 0.25 +
        surface   * 0.20,
        1
    )

    return {
        "overall_grade": overall,
        "estimated_psa_grade": grader.estimate_psa(overall),
        "estimated_bgs_grade": grader.estimate_bgs(overall)
    }