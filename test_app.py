from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class EditorTests(unittest.TestCase):
    def test_change_profile_and_reset(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20)
        app.run()
        self.assertFalse(app.exception)
        initial = [m.value for m in app.metric]
        self.assertEqual(len(initial), 4)
        self.assertEqual(len(app.get("plotly_chart")), 3)
        self.assertEqual(len(app.get("download_button")), 1)

        app.selectbox(key="profile").select("Wave")
        app.selectbox(key="energy").select("Laplacian bending")
        app.slider(key="row").set_value(2)
        app.slider(key="lift").set_value(-0.45)
        app.toggle(key="pinned").set_value(True)
        app.toggle(key="heatmap").set_value(False)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value, "0.00000")
        self.assertNotEqual(app.metric[2].value, initial[2])

        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], initial)
        self.assertTrue(app.toggle(key="heatmap").value)


if __name__ == "__main__":
    unittest.main()
