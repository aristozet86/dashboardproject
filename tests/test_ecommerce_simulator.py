import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "app.py"


class EcommerceSimulatorTest(unittest.TestCase):
    def test_recommendation_adds_to_cart_and_checkout_records_order(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        app.sidebar.radio[0].set_value("7. Simulasi E-commerce").run()

        self.assertFalse(app.exception, [error.message for error in app.exception])
        add_buttons = [
            button
            for button in app.button
            if button.key and button.key.startswith("shop_recommend_")
        ]
        self.assertTrue(add_buttons, "Expected available recommendations in the simulator")

        add_buttons[0].click().run()
        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertEqual(sum(app.session_state["shop_cart"].values()), 1)

        checkout = next(
            button for button in app.button if button.label == "Buat pesanan simulasi"
        )
        checkout.click().run()

        self.assertFalse(app.exception, [error.message for error in app.exception])
        self.assertEqual(len(app.session_state["shop_orders"]), 1)
        self.assertGreater(app.session_state["shop_orders"][0]["total"], 0)
        self.assertEqual(app.session_state["shop_cart"], {})


if __name__ == "__main__":
    unittest.main()
