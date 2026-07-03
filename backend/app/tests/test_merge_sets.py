import unittest
from app.schemas.fashion import ClothingItem
from app.tools.vision.vision_tool import merge_coordinated_sets


def item(id, category, color, box, gender="Women"):
    return ClothingItem(id=id, category=category, color=color,
                        bounding_box=box, gender=gender, confidence=0.9)


class TestMergeSets(unittest.TestCase):
    def test_merge_despite_different_color_words(self):
        # Pieces named with DIFFERENT color words — the old color-family gate
        # would leak these as 3 separate items. New logic must merge to one set.
        items = [
            item(1, "Anarkali Kurta", "Rust", [0.05, 0.30, 0.55, 0.72]),
            item(2, "Palazzo", "Orange", [0.55, 0.30, 0.92, 0.72]),
            item(3, "Dupatta", "Cream", [0.05, 0.20, 0.60, 0.80]),
        ]
        merged = merge_coordinated_sets(items)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].category, "Kurta Set")

    def test_kurti_with_jeans_stays_separate(self):
        # Jeans is intentionally NOT an ethnic set bottom.
        items = [
            item(1, "Kurti", "Blue", [0.10, 0.30, 0.55, 0.70]),
            item(2, "Jeans", "Blue", [0.55, 0.30, 0.95, 0.70]),
        ]
        merged = merge_coordinated_sets(items)
        self.assertEqual(len(merged), 2)

    def test_dupatta_forces_set_even_if_geometry_odd(self):
        items = [
            item(1, "Kurti", "Green", [0.1, 0.3, 0.5, 0.7]),
            item(2, "Churidar", "Teal", [0.1, 0.3, 0.9, 0.7]),
            item(3, "Stole", "Gold", [0.0, 0.1, 0.4, 0.9]),
        ]
        merged = merge_coordinated_sets(items)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].category, "Kurta Set")

    def test_single_top_unchanged(self):
        items = [item(1, "Kurti", "Lavender", [0.1, 0.3, 0.6, 0.7])]
        merged = merge_coordinated_sets(items)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].category, "Kurti")

    def test_set_with_footwear_keeps_footwear_separate(self):
        items = [
            item(1, "Kurta", "Blue", [0.05, 0.30, 0.50, 0.72]),
            item(2, "Salwar", "Blue", [0.50, 0.30, 0.88, 0.72]),
            item(3, "Sandals", "Brown", [0.90, 0.35, 0.99, 0.65]),
        ]
        merged = merge_coordinated_sets(items)
        cats = sorted(m.category for m in merged)
        self.assertEqual(len(merged), 2)
        self.assertIn("Kurta Set", cats)
        self.assertIn("Sandals", cats)


if __name__ == "__main__":
    unittest.main()
