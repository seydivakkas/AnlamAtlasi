import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest


class GuidedWorkflowTests(unittest.TestCase):
    def test_external_file_replaces_active_data_only_on_confirmation(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "news.jsonl"
            source.write_text('{"text":"Yeni haber"}\n{"text":"İkinci haber"}', encoding="utf-8")
            app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=30).run()
            app.button(key="dataset:example").click().run()
            app.radio(key="import:mode").set_value("Yerel dosya yolu").run()
            app.text_input(key="import:path").set_value(str(source)).run()
            app.text_input(key="import:source:revision").set_value("v1")
            next(button for button in app.button if button.label == "Örneği hazırla").click().run()
            self.assertFalse(app.exception or app.error)
            self.assertEqual(len(app.session_state["dataset_records"]), 24)
            app.button(key="dataset:cancel-import").click().run()
            self.assertEqual(len(app.session_state["dataset_records"]), 24)
            next(button for button in app.button if button.label == "Örneği hazırla").click().run()
            app.button(key="dataset:confirm-import").click().run()
            self.assertEqual(len(app.session_state["dataset_records"]), 2)
            self.assertEqual(app.session_state["dataset:source"]["revision"], "v1")
    def test_example_opens_projection_without_losing_data(self):
        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25).run()
        app.button(key="dataset:example").click().run()
        self.assertEqual(len(app.session_state["dataset_records"]), 24)
        app.button(key="dataset:open-projection").click().run()
        self.assertEqual(app.sidebar.radio(key="workspace").value, "İzdüşüm Laboratuvarı")
        self.assertEqual(len(app.session_state["dataset_records"]), 24)
        self.assertFalse(app.exception)

    def test_shared_model_settings_follow_workspace_and_path_changes_revoke_review(self):
        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=25).run()
        app.sidebar.radio(key="workspace").set_value("Türkçe Dil Laboratuvarı").run()
        app.text_input(key="model-ui:path").set_value("bilge-yerel").run()
        app.selectbox(key="model-ui:device").select("cpu").run()
        app.checkbox(key="model-ui:reviewed").check().run()

        app.sidebar.radio(key="workspace").set_value("Benzerlik Laboratuvarı").run()
        self.assertEqual(app.text_input(key="model-ui:path").value, "bilge-yerel")
        self.assertEqual(app.selectbox(key="model-ui:device").value, "cpu")
        self.assertTrue(app.checkbox(key="model-ui:reviewed").value)
        app.text_input(key="model-ui:path").set_value("bilge-yeni").run()
        self.assertFalse(app.checkbox(key="model-ui:reviewed").value)
        self.assertFalse(app.exception)
