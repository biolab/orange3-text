import unittest
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import requests
from AnyQt.QtCore import QItemSelectionModel, QPoint, Qt
from AnyQt.QtTest import QTest
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.tests.utils import simulate

from orangecontrib.text import Corpus
from orangecontrib.text.language import DEFAULT_LANGUAGE, ISO2LANG
from orangecontrib.text.vectorization.text_embedder import (
    DEFAULT_EMBEDDER,
    FASTTEXT_LANGUAGES,
    MODELS,
    TextEmbedder,
    max_tokens,
    uses_word_vectors,
)
from orangecontrib.text.widgets.owdocumentembedding import (
    DOWNLOADED_COLUMN,
    MODEL_COLUMN,
    KeyRole,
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
        if uses_word_vectors(self.embedder):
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
            widget.embedders_proxy.mapFromSource(
                widget.embedders_model.index(row, 0)
            ),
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
        self.assertEqual("Typical use", model.horizontalHeaderItem(7).text())
        self.assertEqual(MODELS["minilm"]["use"],
                         model.item(self.widget._row_of("minilm"), 7).text())
        self.assertEqual(DEFAULT_EMBEDDER, self.widget.embedder)
        self.assertFalse(self.widget.language_cb.isEnabled())
        self.assertFalse(self.widget.aggregator_cb.isEnabled())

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
        self.assertTrue(self.widget.language_cb.isEnabled())
        self.assertTrue(self.widget.aggregator_cb.isEnabled())

        # clearing the selection keeps the selected embedder
        self.widget.embedders_view.clearSelection()
        self.assertEqual("fasttext", self.widget.embedder)
        rows = self.widget.embedders_view.selectionModel().selectedRows()
        self.assertEqual(self.widget._row_of("fasttext"), rows[0].row())

    def test_sorting(self):
        w = self.widget
        proxy, header = w.embedders_proxy, w.embedders_view.horizontalHeader()
        w.embedders_view.resize(1500, 500)
        w.embedders_view.grab()  # lays out the header, so it can be clicked

        def click(column):
            x = header.sectionViewportPosition(column) + 5
            QTest.mouseClick(
                header.viewport(), Qt.LeftButton,
                pos=QPoint(x, header.height() // 2)
            )
            return [proxy.index(row, 0).data(KeyRole)
                    for row in range(proxy.rowCount())]

        def by(field):
            return [MODELS[key][field] for key in order]

        with patch.object(w, "on_change") as on_change:
            order = click(4)
            self.assertEqual(sorted(by("download")), by("download"))
            order = click(4)
            self.assertEqual(sorted(by("download"), reverse=True), by("download"))
            order = click(3)
            sizes = [int(size.split()[0]) for size in by("size")]
            self.assertEqual(sorted(sizes), sizes)
            order = click(MODEL_COLUMN)
            self.assertEqual(sorted(by("name"), key=str.lower), by("name"))
            order = click(6)  # word vectors and Potion have no limit
            tokens = [max_tokens(key) or np.inf for key in order]
            self.assertEqual(sorted(tokens), tokens)

            # sorting keeps the selected model and does not trigger embedding
            on_change.assert_not_called()
            row, = w.embedders_view.selectionModel().selectedRows()
            self.assertEqual(DEFAULT_EMBEDDER, row.data(KeyRole))

            # selecting in a sorted table chooses the visible model
            w.embedders_view.selectRow(2)
            self.assertEqual(order[2], w.embedder)

            if hasattr(header, "setSortIndicatorClearable"):
                click(6)
                self.assertEqual(list(MODELS), click(6))  # the original order
                self.assertEqual(order[2], w.embedder)

    def test_constant_size(self):
        sizes = set()
        for key in MODELS:
            self.select_embedder(key)
            hint = self.widget.controlArea.sizeHint()
            sizes.add((hint.width(), hint.height()))
        self.assertEqual(1, len(sizes))

    def _items(self):
        combo = self.widget.instruction_cb
        return [combo.itemText(i) for i in range(combo.count())]

    def _choose_instruction(self, name):
        simulate.combobox_activate_item(self.widget.instruction_cb, name)

    def _type_instruction(self, text):
        self.widget.instruction_edit.setPlainText(text)
        self.widget.instruction_edit.editingFinished.emit()

    def test_instruction_controls(self):
        w = self.widget
        combo, edit = w.instruction_cb, w.instruction_edit
        for key, n_items, choice, custom in (
            ("harrier", 5, True, True), ("qwen3", 5, True, True),
            ("nomic", 2, True, False), ("potion", 0, False, False),
            ("numberbatch", 0, False, False), ("e5-small", 1, False, False),
            ("bge-m3", 0, False, False), ("fasttext", 0, False, False),
        ):
            with self.subTest(key):
                self.select_embedder(key)
                self.assertEqual(n_items, combo.count())
                self.assertEqual(custom, w.CUSTOM in self._items())
                self.assertEqual(choice, combo.isEnabled())
                self.assertEqual(custom, edit.isEnabled())
                # by default, models that accept any instruction get none
                self.assertEqual(n_items > 0 and not custom, bool(edit.text()))
                self.assertEqual(0 if n_items else -1, combo.currentIndex())

    def test_instruction(self):
        w = self.widget
        self.select_embedder("harrier")
        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        self.assertEqual("None", w.instruction_cb.currentText())
        self.assertEqual("", w.vectorizer.method.instruction)

        self._choose_instruction("Topic")
        self.wait_until_finished()
        topic = "Identify the topic or theme of the given text"
        self.assertEqual(topic, w.instruction_edit.text())
        self.assertEqual(topic, w.vectorizer.method.instruction)
        self.assertIn(topic, w.instruction_edit.toolTip())
        self.assertIsNotNone(self.get_output(w.Outputs.corpus))

        self._type_instruction("Find similar jokes")
        self.assertEqual(w.CUSTOM, w.instruction_cb.currentText())
        self.assertEqual("Find similar jokes", w.vectorizer.method.instruction)

        # typing a suggested instruction selects it
        self._type_instruction(topic)
        self.assertEqual("Topic", w.instruction_cb.currentText())

        # removing the text removes the instruction
        self._type_instruction("  ")
        self.assertEqual("None", w.instruction_cb.currentText())
        self.assertEqual("", w.instruction_edit.text())
        self.assertEqual("", w.vectorizer.method.instruction)
        self.assertEqual({}, w.instructions)

        # without a previous custom instruction, choosing Custom or leaving the
        # editor does not recompute embeddings
        w.custom_instructions = {}
        with patch.object(w, "on_change") as on_change:
            self._choose_instruction(w.CUSTOM)
            w.instruction_edit.editingFinished.emit()
            on_change.assert_not_called()
        self.assertEqual("None", w.instruction_cb.currentText())

    def test_custom_instruction_is_remembered(self):
        w = self.widget
        self.select_embedder("harrier")
        self._type_instruction("Find similar jokes")
        self._choose_instruction("Topic")
        self.select_embedder("qwen3")
        self._choose_instruction(w.CUSTOM)
        self.assertEqual("", w.instruction_edit.text())  # not from Harrier

        self.select_embedder("harrier")
        self.assertEqual("Topic", w.instruction_cb.currentText())
        self._choose_instruction(w.CUSTOM)
        self.assertEqual("Find similar jokes", w.instruction_edit.text())
        self.assertEqual("Find similar jokes", w.init_method().instruction)

        self._choose_instruction("None")
        settings = w.settingsHandler.pack_data(w)
        widget = self.create_widget(OWDocumentEmbedding, stored_settings=settings)
        self.assertEqual("", widget.init_method().instruction)
        simulate.combobox_activate_item(widget.instruction_cb, w.CUSTOM)
        self.assertEqual("Find similar jokes", widget.init_method().instruction)

    def test_word_vectors(self):
        self.send_signal("Corpus", self.corpus)
        for key in ("fasttext", "numberbatch"):
            self.select_embedder(key)
            self.assertTrue(self.widget.language_cb.isEnabled())
            self.assertTrue(self.widget.aggregator_cb.isEnabled())
            self.wait_until_finished()
            self.assertIsNotNone(self.get_output(self.widget.Outputs.corpus))

    def test_instructions_of_embedders(self):
        """Each embedder has its own instruction; they are saved"""
        self.select_embedder("harrier")
        self._type_instruction("Find similar jokes")
        self.select_embedder("nomic")
        self.assertEqual("clustering", self.widget.instruction_edit.text())
        self._choose_instruction("Classification")
        self.assertEqual("classification", self.widget.init_method().instruction)
        self.select_embedder("minilm")
        self.assertIsNone(self.widget.init_method().instruction)
        self.select_embedder("harrier")
        self.assertEqual("Find similar jokes", self.widget.instruction_edit.text())

        settings = self.widget.settingsHandler.pack_data(self.widget)
        widget = self.create_widget(OWDocumentEmbedding, stored_settings=settings)
        self.assertEqual("Find similar jokes", widget.init_method().instruction)
        self.select_embedder("nomic", widget)
        self.assertEqual("classification", widget.init_method().instruction)
        # settings of a widget do not affect new widgets
        self.assertEqual({}, self.create_widget(OWDocumentEmbedding).instructions)

        widget = self.create_widget(
            OWDocumentEmbedding,
            stored_settings={"__version__": 5,
                             "instructions": {"nomic": "no longer supported"}}
        )
        self.assertIn("nomic", widget.instructions)
        self.select_embedder("nomic", widget)
        self.assertEqual("clustering", widget.init_method().instruction)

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

    def test_download_mark_while_embedding(self):
        def download(**_):
            FakeModel.cached = True

        proceed = Event()

        def embed(*_):
            proceed.wait(10)
            raise ValueError

        def mark():
            row = self.widget._row_of(self.widget.embedder)
            return self.widget.embedders_model.item(row, DOWNLOADED_COLUMN).text()

        FakeModel.cached = False
        FakeModel.download = Mock(side_effect=download)
        self.widget._update_download_marks()
        self.assertEqual("", mark())
        with patch.object(FakeModel, "embed", embed):
            try:
                self.send_signal("Corpus", self.corpus)
                self.process_events(lambda: mark() == "✓", timeout=5000)
                self.assertIsNotNone(self.widget.task)  # still embedding
            finally:
                proceed.set()
            self.wait_until_finished()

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

    def test_language_warning(self):
        w = self.widget
        warning = w.Warning.english_only
        self.select_embedder("minilm")
        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        self.assertFalse(warning.is_shown())

        slovenian = Corpus.from_file("slo-opinion-corpus")[:20]
        self.send_signal("Corpus", slovenian)
        self.assertTrue(warning.is_shown())
        self.wait_until_finished()
        self.assertTrue(warning.is_shown())
        self.assertIn("Slovenian", str(warning))
        self.select_embedder("e5-small")
        self.assertFalse(warning.is_shown())
        self.select_embedder("nomic")
        self.assertTrue(warning.is_shown())

        self.send_signal("Corpus", None)
        self.assertFalse(warning.is_shown())

        # language is detected if the corpus does not define it
        slovenian.attributes["language"] = None
        self.send_signal("Corpus", slovenian)
        self.assertTrue(warning.is_shown())

    def test_instruction_edit(self):
        self.select_embedder("harrier")
        edit = self.widget.instruction_edit
        finished = Mock()
        edit.editingFinished.connect(finished)
        edit.setPlainText("Find similar\n jokes")
        QTest.keyClick(edit, Qt.Key_Return)
        finished.assert_called_once()
        self.assertEqual(
            "Find similar jokes", self.widget.init_method().instruction
        )

    def test_truncated(self):
        self.send_signal("Corpus", self.larger_corpus)
        self.wait_until_finished()
        self.assertTrue(self.widget.Warning.truncated.is_shown())
        self.send_signal("Corpus", self.corpus)
        self.wait_until_finished()
        self.assertFalse(self.widget.Warning.truncated.is_shown())

    def test_token_limit(self):
        w = self.widget
        self.assertEqual(512, w.token_limit)
        with patch.object(w, "on_change") as on_change:
            for key, enabled in (
                ("harrier", True), ("e5-small", True), ("minilm", False),
                ("potion", False), ("fasttext", False),
            ):
                self.select_embedder(key)
                self.assertEqual(enabled, w.token_limit_cb.isEnabled())
            self.select_embedder("e5-small")
            on_change.reset_mock()
            simulate.combobox_activate_item(w.token_limit_cb, "1,024")
            on_change.assert_not_called()  # above the maximum of E5 Small
            simulate.combobox_activate_item(w.token_limit_cb, "256")
            on_change.assert_called_once()
        self.assertEqual(256, w.init_method().token_limit)

        settings = w.settingsHandler.pack_data(w)
        widget = self.create_widget(OWDocumentEmbedding, stored_settings=settings)
        self.assertEqual("256", widget.token_limit_cb.currentText())

        # workflows saved before the setting was added use the maximum
        widget = self.create_widget(
            OWDocumentEmbedding,
            stored_settings={"__version__": 4, "embedder": "harrier"}
        )
        self.assertEqual("Maximum", widget.token_limit_cb.currentText())
        self.assertIsNone(widget.init_method().token_limit)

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

    def test_migrate_instruction(self):
        """Existing workflows keep the instruction that used to be fixed"""
        similar = "Retrieve semantically similar text"
        for version, embedder, instruction in (
            (4, "harrier", similar), (4, "qwen3", similar),
            (4, "nomic", "clustering"), (4, "minilm", None),
            (5, "harrier", ""),
        ):
            with self.subTest(version=version, embedder=embedder):
                widget = self.create_widget(
                    OWDocumentEmbedding,
                    stored_settings={"__version__": version, "embedder": embedder}
                )
                self.assertEqual(embedder, widget.embedder)
                self.assertEqual(instruction, widget.init_method().instruction)
        # the former default embedder may be missing in settings
        widget = self.create_widget(
            OWDocumentEmbedding, stored_settings={"__version__": 4}
        )
        self.assertEqual("harrier", widget.embedder)
        self.assertEqual(similar, widget.init_method().instruction)
        # a chosen instruction is kept
        widget = self.create_widget(
            OWDocumentEmbedding,
            stored_settings={"__version__": 4, "embedder": "harrier",
                             "instructions": {"harrier": "Abc"}}
        )
        self.assertEqual("Abc", widget.init_method().instruction)


if __name__ == "__main__":
    unittest.main()
