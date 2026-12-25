import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_generate_and_invalid_seed(self):
        app=Path(__file__).resolve().parents[1]/"app.py"
        page=AppTest.from_file(str(app),default_timeout=60).run()
        self.assertFalse(page.exception)
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.code[0].value),205)
        page.text_input[0].set_value("☃").run()
        page.button[0].click().run()
        self.assertTrue(page.error)


if __name__=="__main__":
    unittest.main()
