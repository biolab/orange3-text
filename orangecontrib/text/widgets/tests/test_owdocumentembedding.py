import unittest
from unittest.mock import Mock, patch

import numpy as np
import requests
from AnyQt.QtCore import QItemSelectionModel
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.tests.utils import simulate

from orangecontrib.text import Corpus
from orangecontrib.text.language import DEFAULT_LANGUAGE, ISO2LANG
from orangecontrib.text.vectorization.text_embedder import (
    DEFAULT_EMBEDDER,
    FASTTEXT_LANGUAGES,
    MODELS,
    TextEmbedder,
)
from orangecontrib.text.widgets.owdocumentembedding import (
    DOWNLOADED_COLUMN,
    OWDocumentEmbedding,
)


class FakeModel:
    """Replaces local models; embeds without files or a subprocess."""
    cached = True
    download = Mock()

    def __init__(self, embedder, language=None):
        self.embedder = embedder
        self.language = language

    def is_cached(self):
        return self.cached

    def embed(self, documents, *args):
        callback = args[-1] if args else None
        if callback:
            callback(1)
        if self.embedder == "fasttext":
            return [None if not tokens else np.ones(300) for tokens in documents]
        dims = MODELS[self.embedder]["dims"]
        embs = np.ones((len(documents), dims)) / np.sqrt(dims)
        truncated = np.array([len(d) > 100 for d in documents])
        return embs, truncated


def fake_model(self, language=None):
    return FakeModel(self.embedder, self.language or language)


@patch.object(TextEmbedder, "model", fake_model)
class TestOWDocumentEmbedding(WidgetTest):
    def setUp(self):
        FakeModel.cached = True
        FakeModel.download = Mock()
        self.widget = self.create_widget(OWDocumentEmbedding)
        self.corpus = Corpus.from_file("deerwester")
        self.larger_corpus = Corpus.from_file("book-excerpts")

    def select_embedder(self, key, widget=None):
        widget = widget or self.widget
        row = widget._row_of(key)
        widget.embedders_view.selectionModel().select(
            widget.embedders_model.index(row, 0),
            QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
        )

    def test_input(self):
        set_data = self.widget.set_data = Mock()
        self.send_signal("Corpus", None)
        set_data.assert_called_with(None)
        sample = self.corpus[:0]
        self.send_signal("Corpus", sample)
        set_data.assert_called_with(sample)
        self.send_signal("Corpus", self.corpus)
        set_data.assert_called_with(self.corpus)

    def test_output(self):
        self.send_signal("Corpus", None)
        self.assertIsNone(self.get_output(self.widget.Outputs.corpus))

        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        result = self.get_output(self.widget.Outputs.corpus)
        self.assertIsInstance(result, Corpus)
        self.assertEqual(len(self.corpus), len(result))
        self.assertEqual(
            MODELS[DEFAULT_EMBEDDER]["dims"],
            len(result.domain.attributes) - len(self.corpus.domain.attributes),
        )
        self.assertTupleEqual(self.corpus.domain.metas, result.domain.metas)
        self.assertIsNone(self.get_output(self.widget.Outputs.skipped))

    def test_table(self):
        model = self.widget.embedders_model
        self.assertEqual(len(MODELS), model.rowCount())
        self.assertEqual("Typical use", model.horizontalHeaderItem(6).text())
        self.assertEqual(MODELS["minilm"]["use"],
                         model.item(self.widget._row_of("minilm"), 6).text())
        self.assertEqual(DEFAULT_EMBEDDER, self.widget.embedder)
        self.assertTrue(self.widget.fasttext_box.isHidden())

        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        self.select_embedder("minilm")
        self.wait_until_finished()
        self.assertEqual("minilm", self.widget.embedder)
        result = self.get_output(self.widget.Outputs.corpus)
        self.assertEqual(
            384, len(result.domain.attributes) - len(self.corpus.domain.attributes)
        )

        self.select_embedder("fasttext")
        self.assertFalse(self.widget.fasttext_box.isHidden())

        # clearing the selection keeps the selected embedder
        self.widget.embedders_view.clearSelection()
        self.assertEqual("fasttext", self.widget.embedder)
        rows = self.widget.embedders_view.selectionModel().selectedRows()
        self.assertEqual(self.widget._row_of("fasttext"), rows[0].row())

    def test_download_marks(self):
        model = self.widget.embedders_model
        self.widget._update_download_marks()
        self.assertEqual("✓", model.item(0, DOWNLOADED_COLUMN).text())
        FakeModel.cached = False
        self.widget._update_download_marks()
        self.assertEqual("", model.item(0, DOWNLOADED_COLUMN).text())

    def test_download(self):
        FakeModel.cached = False
        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        # the widget downloads with progress
        self.assertIn("progress_callback", FakeModel.download.call_args_list[0][1])
        self.assertIsNotNone(self.get_output(self.widget.Outputs.corpus))

    def test_connection_error(self):
        FakeModel.cached = False
        FakeModel.download = Mock(side_effect=requests.ConnectionError)
        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        self.assertIsNone(self.get_output(self.widget.Outputs.corpus))
        self.assertTrue(self.widget.Error.no_connection.is_shown())

        FakeModel.download = Mock(side_effect=requests.HTTPError("404"))
        self.widget.commit.now()
        self.wait_until_finished()
        self.assertFalse(self.widget.Error.no_connection.is_shown())
        self.assertTrue(self.widget.Error.download_error.is_shown())

    def test_unexpected_error(self):
        with patch.object(FakeModel, "embed", side_effect=OSError):
            self.send_signal("Corpus", self.corpus)
            self.wait_until_finished()
        self.assertIsNone(self.get_output(self.widget.Outputs.corpus))
        self.assertTrue(self.widget.Error.unexpected_error.is_shown())

    def test_skipped_documents(self):
        self.select_embedder("fasttext")
        corpus = self.corpus.copy()
        corpus.store_tokens([[] if i % 2 else ["word"] for i in range(len(corpus))])
        with self.assertWarns(RuntimeWarning):
            self.send_signal("Corpus", corpus)
            self.wait_until_finished()
        self.assertEqual(5, len(self.get_output(self.widget.Outputs.corpus)))
        self.assertEqual(4, len(self.get_output(self.widget.Outputs.skipped)))
        self.assertTrue(self.widget.Warning.unsuccessful_embeddings.is_shown())

    def test_truncated(self):
        self.send_signal("Corpus", self.larger_corpus)
        self.wait_until_finished()
        self.assertTrue(self.widget.Warning.truncated.is_shown())
        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        self.assertFalse(self.widget.Warning.truncated.is_shown())

    def test_cancel_embedding(self):
        self.send_signal("Corpus", self.larger_corpus)
        self.widget.cancel_button.click()
        self.wait_until_finished()
        self.assertIsNone(self.get_output(self.widget.Outputs.corpus))

    def test_rerun_on_new_data(self):
        """ Check if embedding is automatically re-run on new data """
        self.send_signal(self.widget.Inputs.corpus, self.corpus[:3])
        self.wait_until_finished()
        self.assertEqual(3, len(self.get_output(self.widget.Outputs.corpus)))

        self.send_signal(self.widget.Inputs.corpus, self.corpus[:1])
        self.wait_until_finished()
        self.assertEqual(1, len(self.get_output(self.widget.Outputs.corpus)))

    def test_corpus_name_preserved(self):
        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        self.assertEqual("deerwester", self.corpus.name)
        result = self.get_output(self.widget.Outputs.corpus)
        self.assertEqual("deerwester", result.name)

        self.select_embedder("fasttext")
        self.wait_until_finished()
        result = self.get_output(self.widget.Outputs.corpus)
        self.assertEqual("deerwester", result.name)

    def test_fasttext_language(self):
        self.select_embedder("fasttext")
        # english corpus
        self.send_signal(self.widget.Inputs.corpus, self.corpus)
        self.assertEqual("en", self.widget.language)

        # slovenian corpus
        self.corpus.attributes["language"] = "sl"
        self.send_signal(self.widget.Inputs.corpus, self.corpus)
        self.assertEqual("sl", self.widget.language)

        # language none: use widget's default language
        self.corpus.attributes["language"] = None
        self.send_signal(self.widget.Inputs.corpus, self.corpus)
        self.assertEqual(DEFAULT_LANGUAGE, self.widget.language)

        # language not supported: use widget's default language
        self.corpus.attributes["language"] = "be"
        self.send_signal(self.widget.Inputs.corpus, self.corpus)
        self.assertEqual(DEFAULT_LANGUAGE, self.widget.language)

        # manually set language
        self.corpus.attributes["language"] = "en"
        self.send_signal(self.widget.Inputs.corpus, self.corpus)
        simulate.combobox_activate_item(self.widget.language_cb, "French")
        self.assertEqual("fr", self.widget.language)
        self.wait_until_finished()
        self.assertEqual(9, len(self.get_output(self.widget.Outputs.corpus)))
        self.assertEqual("fr", self.widget.vectorizer.method.language)

        # providing new corpus should reset language
        self.send_signal(self.widget.Inputs.corpus, self.corpus)
        self.assertEqual("en", self.widget.language)

    def test_language_from_settings(self):
        self.send_signal(self.widget.Inputs.corpus, self.corpus)
        simulate.combobox_activate_item(self.widget.language_cb, "French")
        self.assertEqual("fr", self.widget.language)
        settings = self.widget.settingsHandler.pack_data(self.widget)

        widget = self.create_widget(OWDocumentEmbedding, stored_settings=settings)
        self.send_signal(widget.Inputs.corpus, self.corpus, widget=widget)
        self.assertEqual("fr", widget.language)

    def test_embedder_from_settings(self):
        self.select_embedder("nomic")
        settings = self.widget.settingsHandler.pack_data(self.widget)
        widget = self.create_widget(OWDocumentEmbedding, stored_settings=settings)
        self.assertEqual("nomic", widget.embedder)
        rows = widget.embedders_view.selectionModel().selectedRows()
        self.assertEqual(widget._row_of("nomic"), rows[0].row())

        widget = self.create_widget(
            OWDocumentEmbedding,
            stored_settings={"__version__": 4, "embedder": "unknown"}
        )
        self.assertEqual(DEFAULT_EMBEDDER, widget.embedder)

    @patch("orangecontrib.text.widgets.owdocumentembedding."
           "OWDocumentEmbedding.report_items")
    def test_report(self, mocked_items: Mock):
        for key in ("harrier", "fasttext"):
            self.select_embedder(key)
            self.send_signal(self.widget.Inputs.corpus, self.corpus)
            self.wait_until_finished()
            self.widget.send_report()
            mocked_items.assert_called_once()
            items = dict(mocked_items.call_args[0][0])
            self.assertEqual(MODELS[key]["name"], items["Embedder"])
            mocked_items.reset_mock()

    def test_migrate_settings(self):
        for iso_lang in FASTTEXT_LANGUAGES:
            settings = {"__version__": 2, "language": ISO2LANG[iso_lang]}
            widget = self.create_widget(OWDocumentEmbedding, stored_settings=settings)
            self.assertEqual(iso_lang, widget.language)

        for method, embedder in ((0, "sbert"), (1, "fasttext")):
            settings = {"__version__": 3, "method": method, "language": "sl",
                        "aggregator": "Max"}
            widget = self.create_widget(OWDocumentEmbedding, stored_settings=settings)
            self.assertEqual(embedder, widget.embedder)
            self.assertEqual("Max", widget.aggregator)
        widget = self.create_widget(
            OWDocumentEmbedding, stored_settings={"__version__": 3}
        )
        self.assertEqual("sbert", widget.embedder)


if __name__ == "__main__":
    unittest.main()
