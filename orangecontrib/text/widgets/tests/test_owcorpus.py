import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from AnyQt.QtWidgets import QPushButton
from Orange.data import Table, Domain, StringVariable, ContinuousVariable
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.tests.utils import simulate

from orangewidget.utils.filedialogs import RecentPath

from orangecontrib.text import Corpus
from orangecontrib.text.corpus import get_sample_corpora_dir
from orangecontrib.text.preprocess import RegexpTokenizer
from orangecontrib.text.widgets.owcorpus import OWCorpus


class TestOWCorpus(WidgetTest):
    def setUp(self):
        # don't read or change the user's list of recent files
        patcher = patch(
            "orangewidget.utils.filedialogs.QSettings",
            **{"return_value.value.return_value": []})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.widget: OWCorpus = self.create_widget(OWCorpus)

    def check_output(self, sel_title):
        """
        This function check whether the `sel_title` variable has a title true
        in the output
        """
        output = self.get_output(self.widget.Outputs.corpus)
        for attr in output.domain.variables + output.domain.metas:
            if str(attr) == sel_title:
                # sel_title attribute must be marked as a title
                self.assertTrue(attr.attributes.get("title", False))
            else:
                # others must not be marked as a title
                self.assertFalse(attr.attributes.get("title", False))

    def test_title_combo(self):
        self.wait_until_finished()
        # default corpus dataset
        self.assertEqual(self.widget.corpus.name, "book-excerpts")

        options = self.widget.title_model[:]
        self.assertIn(self.widget.corpus.domain["Text"], options)
        # for this dataset no title variable is selected
        self.assertEqual(None, self.widget.title_variable)
        self.check_output(None)

    def test_title_already_in_dataset(self):
        """
        This dataset already have the title attribute so the title option
        is set to this attribute by default
        """
        # default corpus dataset
        data = Corpus.from_file("election-tweets-2016")
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()

        self.assertEqual(data.domain["Content"], self.widget.title_variable)
        self.check_output("Content")

    def test_title_selection_strategy_title_heading(self):
        """
        When a there is a title, heading, filename attribute, select this one
        as a default title.
        """
        data = Table(
            Domain([], metas=[StringVariable("title"), StringVariable("b"),
                              StringVariable("c")]),
            np.empty((3, 0)),
            metas=[["a" * 100, "a" * 40, "a" * 40],
                   ["b" * 100, "a" * 40, "b" * 30],
                   ["c" * 100, "a" * 40, "b" * 40]]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual(data.domain["title"], self.widget.title_variable)
        self.check_output("title")

        data = Table(
            Domain([], metas=[StringVariable("Title"), StringVariable("b"),
                              StringVariable("c")]),
            np.empty((3, 0)),
            metas=[["a" * 100, "a" * 40, "a" * 40],
                   ["b" * 100, "a" * 40, "b" * 30],
                   ["c" * 100, "a" * 40, "b" * 40]]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual(data.domain["Title"], self.widget.title_variable)
        self.check_output("Title")

        # when title and heading present first select title
        data = Table(
            Domain([], metas=[
                StringVariable("Title"),
                StringVariable("Heading"),
                StringVariable("c")]),
            np.empty((3, 0)),
            metas=[["a" * 100, "a" * 40, "a" * 40],
                   ["b" * 100, "a" * 40, "b" * 30],
                   ["c" * 100, "a" * 40, "b" * 40]]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual(data.domain["Title"], self.widget.title_variable)
        self.check_output("Title")

        data = Table(
            Domain([], metas=[
                StringVariable("Heading"),
                StringVariable("Title"),
                StringVariable("c")]),
            np.empty((3, 0)),
            metas=[["a" * 100, "a" * 40, "a" * 40],
                   ["b" * 100, "a" * 40, "b" * 30],
                   ["c" * 100, "a" * 40, "b" * 40]]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual(data.domain["Title"], self.widget.title_variable)
        self.check_output("Title")

        data = Table(
            Domain([], metas=[
                StringVariable("Heading"),
                StringVariable("Filename"),
                StringVariable("c")]),
            np.empty((3, 0)),
            metas=[["a" * 100, "a" * 40, "a" * 40],
                   ["b" * 100, "a" * 40, "b" * 30],
                   ["c" * 100, "a" * 40, "b" * 40]]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual(data.domain["Heading"], self.widget.title_variable)
        self.check_output("Heading")

    def test_title_selection_strategy_most_unique(self):
        """
        With this test we test whether the selection strategy for a title
        attribute works correctly.
        This one must select the most unique feature.
        """
        data = Table(
            Domain([], metas=[StringVariable("a"), StringVariable("b")]),
            np.empty((3, 0)),
            metas=[["a" * 10, "a" * 10],
                   ["a" * 10, "b" * 10],
                   ["a" * 10, "c" * 10]]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual(data.domain["b"], self.widget.title_variable)
        self.check_output("b")

    def test_title_selection_strategy_shortness(self):
        """
        With this test we test whether the selection strategy for a title
        attribute works correctly.
        Select the uniquest and also short enough, here attribute a is not
        suitable since it has too long title, and c is more unique than b.
        """
        data = Table(
            Domain([], metas=[StringVariable("a"), StringVariable("b"),
                              StringVariable("c")]),
            np.empty((3, 0)),
            metas=[["a" * 100, "a" * 10, "a" * 10],
                   ["b" * 100, "a" * 10, "b" * 10],
                   ["c" * 100, "a" * 10, "b" * 10]]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual(data.domain["c"], self.widget.title_variable)
        self.check_output("c")

    def test_title_selection_strategy_shortest(self):
        """
        With this test we test whether the selection strategy for a title
        attribute works correctly.
        When no variable is short enough we just select the shortest attribute.
        """
        data = Table(
            Domain([], metas=[StringVariable("a"), StringVariable("b"),
                              StringVariable("c")]),
            np.empty((3, 0)),
            metas=[["a" * 100, "a" * 40, "a" * 40],
                   ["b" * 100, "a" * 40, "b" * 30],
                   ["c" * 100, "a" * 40, "b" * 40]]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual(data.domain["c"], self.widget.title_variable)
        self.check_output("c")

    def test_keep_selected_variables(self):
        """
        When domain just slightly changes selected text variables should
        still be same.
        """
        attributes = [
            ContinuousVariable("a"), ContinuousVariable("b"),
            ContinuousVariable("c")]
        metas = [StringVariable("d"), StringVariable("e"),
                 StringVariable("f"), StringVariable("g"),
                 StringVariable("h"), StringVariable("i")]
        data = Table(
            Domain(attributes, metas=metas),
            np.array([[0] * len(attributes)]),
            metas=[["a" * 10] * len(metas)]
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        prew_selected = data.domain.metas[1:3]
        self.widget.used_attrs = prew_selected

        self.send_signal(self.widget.Inputs.data, None)
        self.wait_until_finished()

        data = Table.from_table(
            Domain(attributes[:-1], [], metas=metas), data
        )
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertListEqual(list(prew_selected), self.widget.used_attrs)

    def test_multiple_text_features(self):
        """
        Test whether the widget properly stores multiple text_features. It
        must store them both in text_features and in the attributes of
        attributes.
        """
        data = Corpus.from_file("grimm-tales")
        old_features = len(data.text_features)
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        # add one more text feature, namely Title
        self.widget.used_attrs_model.append(data.domain.metas[0])
        self.widget.update_feature_selection()
        output = self.get_output(self.widget.Outputs.corpus)
        self.assertNotEqual(old_features, len(output.text_features))
        self.assertEqual(len(output.text_features), 2)
        self.assertTrue(output.domain.metas[0].attributes["include"])
        # remove one text feature, namely Content
        self.widget.used_attrs_model.remove(data.domain.metas[2])
        self.widget.update_feature_selection()
        output = self.get_output(self.widget.Outputs.corpus)
        self.assertEqual(len(output.text_features), 1)


    def test_no_text_feature(self):
        """
        Test with data which have empty text_features. Widget should not show
        the error but, should have all features unused.
        """
        # widget already loads book-excerpts from file and store context
        # settings this call restore context settings to default otherwise
        # Text variable is moved to used_attributes by the context
        self.widget.settingsHandler.reset_to_original(self.widget)
        data = Corpus.from_file("book-excerpts")
        data.text_features = []
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertFalse(
            self.widget.Error.corpus_without_text_features.is_shown()
        )
        self.assertEqual(0, len(list(self.widget.used_attrs_model)))
        self.assertListEqual(
            [data.domain["Text"]],
            list(self.widget.unused_attrs_model)
        )

    def test_corpus_without_text_features(self):
        """
        Test if corpus_without_text_features is correctly raised for data
        without text features
        """
        data = Table("iris")
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertTrue(
            self.widget.Error.corpus_without_text_features.is_shown()
        )

    def test_context(self):
        data = Table(Corpus.from_file("book-excerpts"))
        data.attributes["language"] = "sl"
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual("sl", self.widget.language)
        self.assertEqual("sl", self.get_output(self.widget.Outputs.corpus).language)

        # change language to see if context work later when reopened
        simulate.combobox_activate_item(self.widget.controls.language, "Dutch")
        self.assertEqual("nl", self.widget.language)
        self.assertEqual("nl", self.get_output(self.widget.Outputs.corpus).language)

        data1 = Table(Corpus.from_file("deerwester"))
        self.send_signal(self.widget.Inputs.data, data1)
        self.wait_until_finished()
        self.assertEqual("en", self.widget.language)
        self.assertEqual("en", self.get_output(self.widget.Outputs.corpus).language)

        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual("nl", self.widget.language)
        self.assertEqual("nl", self.get_output(self.widget.Outputs.corpus).language)

        # when corpus on input in different language do not match
        data.attributes["language"] = "sk"
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual("sk", self.widget.language)
        self.assertEqual("sk", self.get_output(self.widget.Outputs.corpus).language)

        # different documents in corpus (should not match the context)
        data2 = data[:10]
        data2.attributes["language"] = "sl"
        self.send_signal(self.widget.Inputs.data, data2)
        self.wait_until_finished()
        self.assertEqual("sl", self.widget.language)
        self.assertEqual("sl", self.get_output(self.widget.Outputs.corpus).language)

    def test_guess_language(self):
        data = Table(Corpus.from_file("book-excerpts"))
        # since Table is made from Corpus language attribute is in attributes
        # drop it
        data.attributes = {}
        # change default to something that is not corpus's language
        self.widget.language = "sl"
        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual("en", self.widget.language)
        self.assertEqual("en", self.get_output(self.widget.Outputs.corpus).language)

        # change language to see if context work later when reopened
        simulate.combobox_activate_item(self.widget.controls.language, "Dutch")
        self.assertEqual("nl", self.widget.language)
        self.assertEqual("nl", self.get_output(self.widget.Outputs.corpus).language)

        data1 = Table(Corpus.from_file("deerwester"))
        self.send_signal(self.widget.Inputs.data, data1)
        self.wait_until_finished()
        self.assertEqual("en", self.widget.language)
        self.assertEqual("en", self.get_output(self.widget.Outputs.corpus).language)

        self.send_signal(self.widget.Inputs.data, data)
        self.wait_until_finished()
        self.assertEqual("nl", self.widget.language)
        self.assertEqual("nl", self.get_output(self.widget.Outputs.corpus).language)

        # different documents in corpus (should not match the context)
        data2 = data[:10]
        data2.attributes["language"] = None
        self.send_signal(self.widget.Inputs.data, data2)
        self.wait_until_finished()
        self.assertEqual("en", self.widget.language)
        self.assertEqual("en", self.get_output(self.widget.Outputs.corpus).language)

    def test_language_unpickle(self):
        path = os.path.dirname(__file__)
        file = os.path.abspath(os.path.join(path, "..", "..", "tests",
                                            "data", "book-excerpts.pkl"))
        corpus = Corpus.from_file(file)
        self.send_signal(self.widget.Inputs.data, corpus)
        self.wait_until_finished()
        self.assertEqual(self.widget.language, "en")

    def test_preserve_preprocessing(self):
        """When preprocessed corpus on input preprocessing should be retained"""
        corpus = Corpus.from_file("andersen")
        corpus = RegexpTokenizer()(corpus)

        # preprocessing should be maintained
        self.send_signal(self.widget.Inputs.data, corpus)
        res = self.get_output(self.widget.Outputs.corpus)
        self.assertTrue(res.has_tokens())

        # add additional text feature - preprocessing should be reset
        self.widget.used_attrs_model.append(corpus.domain.metas[0])
        res = self.get_output(self.widget.Outputs.corpus)
        self.assertFalse(res.has_tokens())

        # remove previously added feature - preprocessing should be kept again
        self.widget.used_attrs_model.remove(corpus.domain.metas[0])
        res = self.get_output(self.widget.Outputs.corpus)
        self.assertTrue(res.has_tokens())

    def test_preserve_preprocessing_from_file(self):
        """When preprocessed corpus loaded preprocessing should be retained"""
        corpus = Corpus.from_file("andersen")
        corpus = RegexpTokenizer()(corpus)
        with tempfile.TemporaryDirectory() as tmp_dir:
            file = os.path.join(tmp_dir, "andersen.pkl")
            corpus.save(file)
            self.widget.open_file(file)

            # preprocessing should be maintained
            self.send_signal(self.widget.Inputs.data, corpus)
            res = self.get_output(self.widget.Outputs.corpus)
            self.assertTrue(res.has_tokens())

            # add additional text feature - preprocessing should be reset
            self.widget.used_attrs_model.append(corpus.domain.metas[0])
            res = self.get_output(self.widget.Outputs.corpus)
            self.assertFalse(res.has_tokens())

            # remove previously added feature - preprocessing should be kept again
            self.widget.used_attrs_model.remove(corpus.domain.metas[0])
            res = self.get_output(self.widget.Outputs.corpus)
            self.assertTrue(res.has_tokens())

    def test_migrate_settings(self):
        corpus = Corpus.from_file("book-excerpts")
        self.send_signal(self.widget.Inputs.data, corpus)
        self.wait_until_finished()
        packed_data = self.widget.settingsHandler.pack_data(self.widget)
        packed_data["context_settings"][0].values["language"] = ("French", -2)
        packed_data["context_settings"][0].values["__version__"] = 1

        widget = self.create_widget(OWCorpus, stored_settings=packed_data)
        self.send_signal(self.widget.Inputs.data, corpus, widget=widget)
        self.wait_until_finished(widget=widget)
        self.assertEqual("fr", widget.language)

        packed_data["context_settings"][0].values["language"] = ("Ancient greek", -2)
        widget = self.create_widget(OWCorpus, stored_settings=packed_data)
        self.send_signal(self.widget.Inputs.data, corpus, widget=widget)
        self.wait_until_finished(widget=widget)
        self.assertEqual("grc", widget.language)

        packed_data["context_settings"][0].values["language"] = (None, -2)
        widget = self.create_widget(OWCorpus, stored_settings=packed_data)
        self.send_signal(self.widget.Inputs.data, corpus, widget=widget)
        self.wait_until_finished(widget=widget)
        self.assertIsNone(widget.language)

    def _create_with_env(self, basedir, settings):
        with patch.object(OWCorpus, "workflowEnv", lambda _: {"basedir": basedir}):
            widget = self.create_widget(OWCorpus, stored_settings=settings)
        self.wait_until_finished(widget=widget)
        return widget

    def _assert_missing(self, widget):
        self.assertTrue(widget.Error.file_not_found.is_shown())
        self.assertIsNone(widget.corpus)
        self.assertIsNone(self.get_output(widget.Outputs.corpus, widget=widget))

    def _assert_loaded(self, widget, path, n_documents):
        self.assertFalse(widget.Error.file_not_found.is_shown())
        self.assertEqual(os.path.normpath(path), os.path.normpath(widget.last_path()))
        out = self.get_output(widget.Outputs.corpus, widget=widget)
        self.assertEqual(n_documents, len(out))

    def test_moved_workflow(self):
        sample = os.path.join(get_sample_corpora_dir(), "andersen.tab")
        for folder in ("", "data"):
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as tmp:
                tmp = os.path.realpath(tmp)
                old, new = os.path.join(tmp, "old"), os.path.join(tmp, "new")
                os.makedirs(os.path.join(old, folder))
                path = os.path.join(old, folder, "my.tab")
                shutil.copy(sample, path)

                # file is chosen before the workflow is saved for the first time
                widget = self.create_widget(OWCorpus)
                widget.add_path(path)
                widget.load_file()
                self.wait_until_finished(widget=widget)
                with patch.object(widget, "workflowEnv", lambda: {"basedir": old}):
                    widget.workflowEnvChanged("basedir", old, None)
                settings = widget.settingsHandler.pack_data(widget)
                self.assertNotIn("recent_paths", settings)
                self.assertNotIn("recent_files", settings)

                os.rename(old, new)
                widget = self._create_with_env(new, settings)
                self._assert_loaded(widget, os.path.join(new, folder, "my.tab"), 3)

    def test_missing_file(self):
        path = os.path.abspath("/no/such/folder/my.tab")
        settings = {"active_path": RecentPath(path, None, None), "__version__": 3}
        widget = self._create_with_env("/no/such/folder", settings)
        self._assert_missing(widget)
        self.assertEqual(path, os.path.normpath(widget.last_path()))
        self.assertIn("my.tab", widget.file_combo.currentText())
        self.assertIsNone(widget.title_variable)

        # data on input is used instead of the missing file
        self.send_signal(
            widget.Inputs.data, Corpus.from_file("andersen"), widget=widget)
        self.wait_until_finished(widget=widget)
        self.assertFalse(widget.Error.file_not_found.is_shown())
        self.assertIsNotNone(self.get_output(widget.Outputs.corpus, widget=widget))

        self.send_signal(widget.Inputs.data, None, widget=widget)
        self._assert_missing(widget)

    def test_file_disappears(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "my.tab")
            shutil.copy(os.path.join(get_sample_corpora_dir(), "andersen.tab"), path)
            self.widget.add_path(path)
            self.widget.load_file()
            self.wait_until_finished()
            self.assertEqual(3, len(self.get_output(self.widget.Outputs.corpus)))
        self.widget.load_file()
        self._assert_missing(self.widget)

    def test_unreadable_file(self):
        self.wait_until_finished()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "my.xlsx")
            with open(path, "w", encoding="utf8") as f:
                f.write("this is not a spreadsheet")
            self.widget.add_path(path)
            self.widget.load_file()
            self.wait_until_finished()
        self.assertTrue(self.widget.Error.read_file.is_shown())
        self.assertIsNone(self.get_output(self.widget.Outputs.corpus))

    def test_select_file(self):
        self.wait_until_finished()
        combo = self.widget.file_combo
        self.assertEqual(5, combo.count())
        # another widget changes the shared list
        self.widget.recent_paths.reverse()
        index = [combo.itemText(i).endswith("grimm-tales-selected.tab")
                 for i in range(combo.count())].index(True)
        simulate.combobox_activate_index(combo, index)
        self.wait_until_finished()
        self.assertEqual("grimm-tales-selected", self.widget.corpus.name)
        self.assertIn("grimm-tales-selected", combo.currentText())
        self.assertEqual(5, combo.count())

    def test_browse(self):
        self.wait_until_finished()
        path = os.path.join(get_sample_corpora_dir(), "andersen.tab")
        browse, reload_ = self.widget.file_box.findChildren(QPushButton)
        with patch(
            "orangecontrib.text.widgets.owcorpus.QFileDialog.getOpenFileName",
            return_value=(path, ""),
        ) as dialog:
            browse.click()
            self.wait_until_finished()
            self.assertEqual("andersen", self.widget.corpus.name)
            self.assertEqual(
                os.path.normpath(get_sample_corpora_dir()),
                os.path.normpath(dialog.call_args[0][2]))
            self.widget.browse_documentation.click()
            self.assertEqual(get_sample_corpora_dir(), dialog.call_args[0][2])
        reload_.click()
        self.wait_until_finished()
        self.assertEqual("andersen", self.widget.corpus.name)

    def test_migrate_recent_files(self):
        def migrated(*files):
            settings = {"recent_files": list(files), "__version__": 2}
            return self._create_with_env(tmp, settings)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = os.path.realpath(tmp)
            widget = migrated("andersen.tab", "book-excerpts.tab")
            self.assertEqual("andersen", widget.corpus.name)
            self.assertEqual("sample-corpora", widget.active_path.prefix)
            self.assertEqual("andersen.tab", widget.recent_paths[0].basename)
            self.assertEqual(5, len(widget.recent_paths))

            # sample corpus from another computer
            for path in ("/Users/ana/env/orangecontrib/text/datasets/andersen.tab",
                         r"C:\Orange\orangecontrib\text\datasets\andersen.tab"):
                self.assertEqual("andersen", migrated(path).corpus.name)

            widget = migrated("(none)")
            self.assertEqual("book-excerpts", widget.corpus.name)

            widget = migrated(
                "/no/such/my.tab", "/no/such/other.tab", "book-excerpts.tab")
            self._assert_missing(widget)
            self.assertNotIn(
                "other.tab", [p.basename for p in widget.recent_paths])

            # own file, now in the folder with the workflow
            path = os.path.join(tmp, "my.tab")
            shutil.copy(os.path.join(get_sample_corpora_dir(), "andersen.tab"), path)
            for old in ("/no/such/my.tab", r"C:\Users\ana\my.tab"):
                self._assert_loaded(migrated(old, "book-excerpts.tab"), path, 3)


if __name__ == "__main__":
    unittest.main()
