from typing import Any, Dict, Optional

import requests
from AnyQt.QtCore import (
    Qt, QItemSelectionModel, QSortFilterProxyModel, pyqtSignal as Signal
)
from AnyQt.QtGui import QStandardItem, QStandardItemModel
from AnyQt.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QGridLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QTableView,
    QVBoxLayout,
)
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.concurrent import TaskState
from Orange.widgets.widget import Msg, Output, OWWidget

from orangecontrib.text.corpus import Corpus
from orangecontrib.text.language import (
    DEFAULT_LANGUAGE,
    ISO2LANG,
    LANG2ISO,
    LanguageModel,
    detect_language,
)
from orangecontrib.text.vectorization.local_models import INSTRUCTIONS
from orangecontrib.text.vectorization.text_embedder import (
    AGGREGATORS,
    DEFAULT_EMBEDDER,
    FASTTEXT_LANGUAGES,
    MODELS,
    TextEmbedder,
    max_tokens,
    uses_word_vectors,
)
from orangecontrib.text.widgets.utils.owbasevectorizer import (
    OWBaseVectorizer,
    Vectorizer,
)

# kept for compatibility (settings migration, imports)
LANGUAGES = FASTTEXT_LANGUAGES

KeyRole = Qt.UserRole + 1
SortRole = Qt.UserRole + 2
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
            task_state.set_partial_result(None)  # mark the model as downloaded
        super().run(hidden, task_state)

    def _transform(self, callback):
        embeddings, skipped = self.method.transform(self.corpus, callback=callback)
        self.new_corpus = embeddings
        self.skipped_documents = skipped
        self.n_truncated = self.method.n_truncated


class InstructionEdit(QPlainTextEdit):
    """Multi-line editor of a single paragraph; Enter finishes editing"""
    editingFinished = Signal()

    def __init__(self):
        super().__init__(tabChangesFocus=True)
        # height is determined by the adjacent controls
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)

    def text(self) -> str:
        return " ".join(self.toPlainText().split())

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.editingFinished.emit()
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        if event.reason() != Qt.PopupFocusReason:  # context menu
            self.editingFinished.emit()


class OWDocumentEmbedding(OWBaseVectorizer):
    name = "Document Embedding"
    description = "Document embedding using pretrained models."
    keywords = (
        "embedding, document embedding, text embedding, fasttext, bert, sbert, "
        "harrier, minilm, e5, nomic, bge, qwen, specter, potion, numberbatch"
    )
    icon = "icons/TextEmbedding.svg"
    priority = 300

    settings_version = 5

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
        english_only = Msg(
            "{} is for English, but the corpus is in {}. Try E5 Small."
        )

    embedder: str = Setting(default=DEFAULT_EMBEDDER)
    language: str = Setting(default=DEFAULT_LANGUAGE, schema_only=True)
    aggregator: str = Setting(default="Mean")
    #: Instructions chosen for embedders, if different from the default
    instructions: Dict[str, str] = Setting({}, schema_only=True)
    #: The last instructions written by the user, offered as Custom
    custom_instructions: Dict[str, str] = Setting({}, schema_only=True)

    #: Longer documents are truncated; 0 for the maximum of the model
    token_limit: int = Setting(512)

    CUSTOM = "Custom"
    #: In news articles, 512 tokens gave as good results as the whole text
    TOKEN_LIMITS = {256: "256", 512: "512", 1024: "1,024", 0: "Maximum"}

    def __init__(self):
        super().__init__()
        self.cancel_button = QPushButton(
            "Cancel", icon=self.style().standardIcon(QStyle.SP_DialogCancelButton)
        )
        # Enter in the line edit must not press the button
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.cancel)
        self.buttonsArea.layout().addWidget(self.cancel_button)
        self.cancel_button.setDisabled(True)
        #: Language of the corpus, detected if the corpus does not define it
        self.corpus_language = None
        # it should be only set when setting loaded from schema/workflow
        self.__pending_language = self.language

    def _add_hide_checkbox(self):
        gui.checkBox(
            self.buttonsArea, self, "hidden_cb", "Hide embedding attributes",
            callback=self.commit.deferred,
        )

    def create_configuration_layout(self):
        if self.embedder not in MODELS:
            self.embedder = DEFAULT_EMBEDDER
        layout = QVBoxLayout()

        self.embedders_model = QStandardItemModel(self)
        self.embedders_model.setHorizontalHeaderLabels(
            ["", "Model", "Year", "Size", "Download", "Dims", "Max tokens",
             "Typical use"]
        )
        tooltips = [
            "Downloaded", None, "Year of publication", "Number of parameters",
            "Size of downloaded files; for word vectors, of those for English",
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
                QStandardItem(f"{info['download']} MB"),
                QStandardItem(str(info["dims"])),
                QStandardItem(f"{tokens:,}" if tokens else "–"),
                QStandardItem(info["use"]),
            ]
            row[0].setData(key, KeyRole)
            sort_values = [
                1, info["name"], info["year"], float(info["size"].split()[0]),
                info["download"], info["dims"], float(tokens or "inf"),
                info["use"],
            ]
            for item, value in zip(row, sort_values):
                item.setData(value, SortRole)
            for item in row:
                item.setEditable(False)
                item.setToolTip(info["description"])
            for item in row[2:7]:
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
        # a proxy can restore the original order, a sorted model can not
        self.embedders_proxy = QSortFilterProxyModel(
            self, sortRole=SortRole, sortCaseSensitivity=Qt.CaseInsensitive
        )
        self.embedders_proxy.setSourceModel(self.embedders_model)
        view.setModel(self.embedders_proxy)
        view.verticalHeader().hide()
        view.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        header = view.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(MODEL_COLUMN, QHeaderView.Stretch)
        header.setHighlightSections(False)
        header.setSortIndicator(-1, Qt.AscendingOrder)
        if hasattr(header, "setSortIndicatorClearable"):  # Qt >= 6.1
            header.setSortIndicatorClearable(True)
        view.setSortingEnabled(True)
        view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout.addWidget(view)

        layout.addLayout(self._create_model_settings())

        self._update_download_marks()
        self._fit_view()
        self._select_embedder_row()
        view.selectionModel().selectionChanged.connect(self._on_embedder_selected)
        return layout

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_view()  # sizes are known only after the style is applied

    def _create_model_settings(self) -> QGridLayout:
        """
        Settings of particular embedders. They are always shown, and disabled
        for other embedders, so that the widget does not change its size.
        """
        self.instruction_cb = QComboBox()
        self.instruction_cb.activated.connect(self._on_instruction_selected)
        self.instruction_edit = InstructionEdit()
        self.instruction_edit.editingFinished.connect(self._on_instruction_edited)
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
        self.token_limit_cb = QComboBox()
        for limit, text in self.TOKEN_LIMITS.items():
            self.token_limit_cb.addItem(text, limit)
        if self.token_limit not in self.TOKEN_LIMITS:
            self.token_limit = 512
        self.token_limit_cb.setCurrentIndex(
            self.token_limit_cb.findData(self.token_limit)
        )
        self.token_limit_cb.activated.connect(self._on_token_limit_selected)
        for combo in (
            self.instruction_cb, self.token_limit_cb,
            self.language_cb, self.aggregator_cb
        ):
            combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            combo.setMinimumWidth(150)

        self.instruction_label = QLabel("Instruction:")
        self.token_limit_label = QLabel("Max. tokens:")
        language_label = QLabel("Language:")
        aggregator_label = QLabel("Aggregator:")
        self.word_vector_controls = (
            language_label, self.language_cb, aggregator_label, self.aggregator_cb
        )
        grid = QGridLayout()
        grid.setContentsMargins(4, 4, 4, 0)
        grid.setColumnStretch(3, 1)
        grid.addWidget(self.instruction_label, 0, 0)
        grid.addWidget(self.instruction_cb, 0, 1)
        grid.addWidget(self.instruction_edit, 0, 2, 2, 2)
        grid.addWidget(self.token_limit_label, 1, 0)
        grid.addWidget(self.token_limit_cb, 1, 1)
        grid.addWidget(language_label, 2, 0)
        grid.addWidget(self.language_cb, 2, 1)
        grid.addWidget(aggregator_label, 2, 2)
        grid.addWidget(self.aggregator_cb, 2, 3, Qt.AlignLeft)
        return grid

    def _fit_view(self):
        view = self.embedders_view
        view.resizeColumnsToContents()
        header = view.horizontalHeader()
        width = sum(header.sectionSize(i) for i in range(header.count()))
        view.resizeRowsToContents()
        height = max(header.sizeHint().height(), header.height()) \
            + view.verticalHeader().length()
        frame = 2 * view.frameWidth()
        view.setMinimumWidth(width + frame + 24)
        view.setFixedHeight(height + frame)

    def _row_of(self, key: str) -> int:
        for row in range(self.embedders_model.rowCount()):
            if self.embedders_model.item(row, 0).data(KeyRole) == key:
                return row
        return 0

    def _select_embedder_row(self):
        index = self.embedders_proxy.mapFromSource(
            self.embedders_model.index(self._row_of(self.embedder), 0)
        )
        self.embedders_view.selectionModel().select(
            index,
            QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
        )
        self.embedders_view.setCurrentIndex(index)
        self.embedders_view.scrollTo(index)
        self._update_embedder_controls()

    def _update_embedder_controls(self):
        words = uses_word_vectors(self.embedder)
        for control in self.word_vector_controls:
            control.setEnabled(words)
            control.setToolTip(
                "" if words else "Used only by fastText and Numberbatch"
            )

        tokens = max_tokens(self.embedder)
        limited = tokens is not None and tokens > min(filter(None, self.TOKEN_LIMITS))
        self.token_limit_label.setEnabled(limited)
        self.token_limit_cb.setEnabled(limited)
        if limited:
            tip = "Longer documents are truncated. Embedding time is " \
                  "proportional to the number of tokens.\n" \
                  f"The maximum for this model is {tokens:,}."
        elif tokens is None:
            tip = "This model always uses the whole document"
        else:
            tip = f"This model always uses at most {tokens} tokens"
        self.token_limit_cb.setToolTip(tip)

        model = MODELS[self.embedder]["model"]
        instructions = getattr(model, "Instructions", {})
        custom = getattr(model, "CustomInstructions", False)
        self.instruction_cb.clear()
        self.instruction_cb.addItems(list(instructions))
        if custom:
            self.instruction_cb.addItem(self.CUSTOM)
        self.instruction_label.setEnabled(bool(instructions))
        self.instruction_cb.setEnabled(self.instruction_cb.count() > 1)
        self.instruction_edit.setEnabled(custom)
        self.instruction_edit.setPlaceholderText(
            "The model gets only the document"
            if instructions else "Not used by this model"
        )
        self._show_instruction()

    def _on_token_limit_selected(self, index: int):
        old = max_tokens(self.embedder, self.token_limit)
        self.token_limit = self.token_limit_cb.itemData(index)
        if max_tokens(self.embedder, self.token_limit) != old:
            self.on_change()
        else:
            self.update_method()

    def _instruction(self) -> Optional[str]:
        """Instruction for the current embedder; None if it does not use them"""
        model = MODELS[self.embedder]["model"]
        instructions = getattr(model, "Instructions", {})
        if not instructions:
            return None
        text = self.instructions.get(self.embedder)
        if text and (model.CustomInstructions or text in instructions.values()):
            return text
        return model.default_instruction()

    def _show_instruction(self):
        text = self._instruction()
        self.instruction_edit.setPlainText(text or "")
        if text is None:
            tip = "This model was trained without instructions"
        else:
            model = MODELS[self.embedder]["model"]
            texts = list(model.Instructions.values())
            self.instruction_cb.setCurrentIndex(
                texts.index(text) if text in texts else len(texts)
            )
            tip = "Tells the model what kind of similarity matters. " \
                  "The model receives:\n\n" + model.prompt_for(text) + "<document>"
        self.instruction_cb.setToolTip(tip)
        self.instruction_edit.setToolTip(tip)

    def _set_instruction(self, text: str):
        old = self._instruction()
        default = MODELS[self.embedder]["model"].default_instruction()
        instructions = dict(self.instructions)
        instructions.pop(self.embedder, None)
        if text and text != default:
            instructions[self.embedder] = text
        self.instructions = instructions
        if text and text not in \
                MODELS[self.embedder]["model"].Instructions.values():
            self.custom_instructions = {
                **self.custom_instructions, self.embedder: text
            }
        self._show_instruction()
        if self._instruction() != old:
            self.on_change()

    def _on_instruction_selected(self, index: int):
        texts = list(MODELS[self.embedder]["model"].Instructions.values())
        if index < len(texts):
            self._set_instruction(texts[index])
        else:  # custom: let the user edit their last or the current text
            text = self.custom_instructions.get(self.embedder)
            if text:
                self._set_instruction(text)
            self.instruction_edit.setFocus()
            self.instruction_edit.selectAll()

    def _on_instruction_edited(self):
        text = self.instruction_edit.text()
        if text != self._instruction():
            self._set_instruction(text)
        else:
            self._show_instruction()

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
            item.setData(0 if cached else 1, SortRole)  # downloaded first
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
            self._check_language()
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

        self.corpus_language = None
        if corpus and corpus.text_features:
            self.corpus_language = corpus.language or detect_language(corpus)

        self._update_download_marks()
        super().set_data(corpus)
        self._check_language()

    def _check_language(self):
        self.Warning.english_only.clear()
        info = MODELS[self.embedder]
        if info.get("english_only") and self.corpus_language not in (None, "en"):
            language = ISO2LANG.get(self.corpus_language, self.corpus_language)
            self.Warning.english_only(info["name"], language)

    def init_method(self):
        if self.aggregator not in AGGREGATORS:
            self.aggregator = "Mean"
        return TextEmbedder(
            self.embedder, language=self.language, aggregator=self.aggregator,
            instruction=self._instruction(), token_limit=self.token_limit or None,
        )

    def update_method(self):
        self.vectorizer = EmbeddingVectorizer(self.init_method(), self.corpus)

    @gui.deferred
    def commit(self):
        self.Error.clear()
        self.Warning.clear()
        self._check_language()
        self.cancel_button.setDisabled(False)
        super().commit()

    def on_partial_result(self, _):
        self._update_download_marks()

    def on_done(self, result):
        self.cancel_button.setDisabled(True)
        self._update_download_marks()
        skipped = self.vectorizer.skipped_documents
        self.Outputs.skipped.send(skipped)
        if skipped is not None and len(skipped) > 0:
            self.Warning.unsuccessful_embeddings(len(skipped))
        if self.vectorizer.n_truncated:
            self.Warning.truncated(
                self.vectorizer.n_truncated,
                f"{max_tokens(self.embedder, self.token_limit):,}"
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
        if version is None or version < 5:
            # before version 5, documents were truncated only to the maximum
            settings.setdefault("token_limit", 0)
            # and these embedders always used this instruction
            embedder = settings.setdefault("embedder", "harrier")  # former default
            if embedder in ("harrier", "qwen3"):
                instructions = dict(settings.get("instructions") or {})
                instructions.setdefault(embedder, INSTRUCTIONS["Similar meaning"])
                settings["instructions"] = instructions


if __name__ == "__main__":
    from orangewidget.utils.widgetpreview import WidgetPreview

    WidgetPreview(OWDocumentEmbedding).run(Corpus.from_file("book-excerpts"))
