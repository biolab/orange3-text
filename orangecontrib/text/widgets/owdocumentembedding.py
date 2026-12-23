from typing import Any, Dict, Optional

import requests
from AnyQt.QtCore import Qt, QItemSelectionModel
from AnyQt.QtGui import QStandardItem, QStandardItemModel
from AnyQt.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QHeaderView,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTableView,
    QVBoxLayout,
    QWidget,
)
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.concurrent import TaskState
from Orange.widgets.widget import Msg, Output, OWWidget

from orangecontrib.text.corpus import Corpus
from orangecontrib.text.language import DEFAULT_LANGUAGE, LANG2ISO, LanguageModel
from orangecontrib.text.vectorization.text_embedder import (
    AGGREGATORS,
    DEFAULT_EMBEDDER,
    FASTTEXT_LANGUAGES,
    MODELS,
    TextEmbedder,
    max_tokens,
)
from orangecontrib.text.widgets.utils.owbasevectorizer import (
    OWBaseVectorizer,
    Vectorizer,
)

# kept for compatibility (settings migration, imports)
LANGUAGES = FASTTEXT_LANGUAGES

KeyRole = Qt.UserRole + 1
DOWNLOADED_COLUMN, MODEL_COLUMN = 0, 1


class EmbeddingVectorizer(Vectorizer):
    skipped_documents = None
    n_truncated = 0

    def run(self, hidden: bool, task_state: TaskState):
        model = self.method.model(self.corpus.language)
        if self.new_corpus is None and not model.is_cached():
            def progress(count, total):
                if task_state.is_interruption_requested():
                    raise Exception  # pylint: disable=broad-exception-raised
                if total > 0:
                    task_state.set_progress_value(count / total * 100)

            task_state.set_status("Downloading model ...")
            try:
                model.download(progress_callback=progress)
            finally:
                task_state.set_status("")
                task_state.set_progress_value(0)
        super().run(hidden, task_state)

    def _transform(self, callback):
        embeddings, skipped = self.method.transform(self.corpus, callback=callback)
        self.new_corpus = embeddings
        self.skipped_documents = skipped
        self.n_truncated = self.method.n_truncated


class OWDocumentEmbedding(OWBaseVectorizer):
    name = "Document Embedding"
    description = "Document embedding using pretrained models."
    keywords = (
        "embedding, document embedding, text embedding, fasttext, bert, sbert, "
        "harrier, minilm, e5, nomic, bge, qwen, specter"
    )
    icon = "icons/TextEmbedding.svg"
    priority = 300

    buttons_area_orientation = Qt.Vertical
    settings_version = 4

    class Outputs(OWBaseVectorizer.Outputs):
        skipped = Output("Skipped documents", Corpus)

    class Error(OWWidget.Error):
        no_connection = Msg(
            "The model could not be downloaded. Please check the internet "
            "connection."
        )
        download_error = Msg("The model could not be downloaded: {}")
        unexpected_error = Msg("Embedding error: {}")

    class Warning(OWWidget.Warning):
        unsuccessful_embeddings = Msg(
            "{} documents without known words were skipped."
        )
        truncated = Msg("{} documents were truncated to {} tokens.")

    embedder: str = Setting(default=DEFAULT_EMBEDDER)
    language: str = Setting(default=DEFAULT_LANGUAGE, schema_only=True)
    aggregator: str = Setting(default="Mean")

    def __init__(self):
        super().__init__()
        self.cancel_button = QPushButton(
            "Cancel", icon=self.style().standardIcon(QStyle.SP_DialogCancelButton)
        )
        self.cancel_button.clicked.connect(self.cancel)
        self.buttonsArea.layout().addWidget(self.cancel_button)
        self.cancel_button.setDisabled(True)
        # it should be only set when setting loaded from schema/workflow
        self.__pending_language = self.language

    def create_configuration_layout(self):
        if self.embedder not in MODELS:
            self.embedder = DEFAULT_EMBEDDER
        layout = QVBoxLayout()

        self.embedders_model = QStandardItemModel(self)
        self.embedders_model.setHorizontalHeaderLabels(
            ["", "Model", "Year", "Size", "Dims", "Max tokens", "Typical use"]
        )
        tooltips = [
            "Downloaded", None, "Year of publication", "Number of parameters",
            "Embedding dimensions",
            "Documents are truncated to this number of tokens", None,
        ]
        for column, tip in enumerate(tooltips):
            if tip:
                self.embedders_model.horizontalHeaderItem(column).setToolTip(tip)
        for key, info in MODELS.items():
            tokens = max_tokens(key)
            row = [
                QStandardItem(),
                QStandardItem(info["name"]),
                QStandardItem(str(info["year"])),
                QStandardItem(info["size"]),
                QStandardItem(str(info["dims"])),
                QStandardItem(f"{tokens:,}" if tokens else "–"),
                QStandardItem(info["use"]),
            ]
            row[0].setData(key, KeyRole)
            for item in row:
                item.setEditable(False)
                item.setToolTip(info["description"])
            for item in row[2:6]:
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row[DOWNLOADED_COLUMN].setTextAlignment(Qt.AlignCenter)
            self.embedders_model.appendRow(row)

        view = self.embedders_view = QTableView(
            selectionBehavior=QAbstractItemView.SelectRows,
            selectionMode=QAbstractItemView.SingleSelection,
            editTriggers=QAbstractItemView.NoEditTriggers,
            showGrid=False,
            cornerButtonEnabled=False,
            wordWrap=False,
            horizontalScrollBarPolicy=Qt.ScrollBarAlwaysOff,
        )
        view.setModel(self.embedders_model)
        view.verticalHeader().hide()
        view.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        header = view.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(MODEL_COLUMN, QHeaderView.Stretch)
        header.setHighlightSections(False)
        view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout.addWidget(view)

        self.fasttext_box = QWidget()
        form = QFormLayout(self.fasttext_box)
        form.setContentsMargins(0, 0, 0, 0)
        self.language_cb = gui.comboBox(
            None,
            self,
            "language",
            model=LanguageModel(languages=FASTTEXT_LANGUAGES),
            sendSelectedValue=True,  # value is actual string not index
            callback=self._on_language_changed,
            searchable=True,
        )
        self.aggregator_cb = gui.comboBox(
            None,
            self,
            "aggregator",
            items=AGGREGATORS,
            sendSelectedValue=True,  # value is actual string not index
            callback=self.on_change,
        )
        form.addRow("Language:", self.language_cb)
        form.addRow("Aggregator:", self.aggregator_cb)
        layout.addWidget(self.fasttext_box)

        self._update_download_marks()
        self._fit_view()
        self._select_embedder_row()
        view.selectionModel().selectionChanged.connect(self._on_embedder_selected)
        return layout

    def _fit_view(self):
        view = self.embedders_view
        view.resizeColumnsToContents()
        header = view.horizontalHeader()
        width = sum(header.sectionSize(i) for i in range(header.count()))
        height = header.sizeHint().height() + sum(
            view.rowHeight(i) for i in range(self.embedders_model.rowCount())
        )
        frame = 2 * view.frameWidth()
        view.setMinimumWidth(width + frame + 24)
        view.setFixedHeight(height + frame)

    def _row_of(self, key: str) -> int:
        for row in range(self.embedders_model.rowCount()):
            if self.embedders_model.item(row, 0).data(KeyRole) == key:
                return row
        return 0

    def _select_embedder_row(self):
        index = self.embedders_model.index(self._row_of(self.embedder), 0)
        self.embedders_view.selectionModel().select(
            index,
            QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
        )
        self.embedders_view.setCurrentIndex(index)
        self.embedders_view.scrollTo(index)
        self._update_embedder_controls()

    def _update_embedder_controls(self):
        self.fasttext_box.setVisible(self.embedder == "fasttext")

    def _update_download_marks(self):
        for row in range(self.embedders_model.rowCount()):
            key = self.embedders_model.item(row, 0).data(KeyRole)
            try:
                language = self.language
                cached = TextEmbedder(key, language=language).model().is_cached()
            except ValueError:
                cached = False
            item = self.embedders_model.item(row, DOWNLOADED_COLUMN)
            item.setText("✓" if cached else "")
            size = MODELS[key]["download"]
            item.setToolTip(
                "Downloaded" if cached
                else f"Downloads ≈{size:,} MB on first use"
            )

    def _on_embedder_selected(self):
        rows = self.embedders_view.selectionModel().selectedRows()
        if not rows:  # keep the selection
            self._select_embedder_row()
            return
        key = rows[0].data(KeyRole)
        if key != self.embedder:
            self.embedder = key
            self._update_embedder_controls()
            self.on_change()

    def _on_language_changed(self):
        self._update_download_marks()
        self.on_change()

    @OWBaseVectorizer.Inputs.corpus
    def set_data(self, corpus):
        # set language from corpus as selected language
        if corpus and corpus.language in FASTTEXT_LANGUAGES:
            self.language = corpus.language
        else:
            # if Corpus's language not supported use default language
            self.language = DEFAULT_LANGUAGE

        # when workflow loaded use language saved in workflow
        if self.__pending_language is not None:
            self.language = self.__pending_language
            self.__pending_language = None

        self._update_download_marks()
        super().set_data(corpus)

    def init_method(self):
        if self.aggregator not in AGGREGATORS:
            self.aggregator = "Mean"
        return TextEmbedder(
            self.embedder, language=self.language, aggregator=self.aggregator
        )

    def update_method(self):
        self.vectorizer = EmbeddingVectorizer(self.init_method(), self.corpus)

    @gui.deferred
    def commit(self):
        self.Error.clear()
        self.Warning.clear()
        self.cancel_button.setDisabled(False)
        super().commit()

    def on_done(self, result):
        self.cancel_button.setDisabled(True)
        self._update_download_marks()
        skipped = self.vectorizer.skipped_documents
        self.Outputs.skipped.send(skipped)
        if skipped is not None and len(skipped) > 0:
            self.Warning.unsuccessful_embeddings(len(skipped))
        if self.vectorizer.n_truncated:
            self.Warning.truncated(
                self.vectorizer.n_truncated, f"{max_tokens(self.embedder):,}"
            )
        super().on_done(result)

    def on_exception(self, ex: Exception):
        self.cancel_button.setDisabled(True)
        self._update_download_marks()
        if isinstance(ex, (requests.ConnectionError, requests.Timeout)):
            self.Error.no_connection()
        elif isinstance(ex, requests.HTTPError):
            self.Error.download_error(str(ex))
        else:
            self.Error.unexpected_error(str(ex))
        self.cancel()

    def cancel(self):
        self.Outputs.skipped.send(None)
        self.cancel_button.setDisabled(True)
        super().cancel()

    @classmethod
    def migrate_settings(cls, settings: Dict[str, Any], version: Optional[int]):
        if version is None or version < 2:
            # before version 2 settings were indexes now they are strings
            # with language name and selected aggregator name
            if "language" in settings:
                settings["language"] = LANGUAGES[settings["language"]]
            if "aggregator" in settings:
                settings["aggregator"] = AGGREGATORS[settings["aggregator"]]
        if (version is None or version < 3) and "language" in settings:
            # before version 3 language settings were language names, transform to ISO
            settings["language"] = LANG2ISO[settings["language"]]
        if version is None or version < 4:
            # before version 4, embedders were server-based: 0 - SBERT, 1 - fastText
            method = settings.pop("method", 0)
            settings["embedder"] = "fasttext" if method == 1 else "sbert"


if __name__ == "__main__":
    from orangewidget.utils.widgetpreview import WidgetPreview

    WidgetPreview(OWDocumentEmbedding).run(Corpus.from_file("book-excerpts"))
