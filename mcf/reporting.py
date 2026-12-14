from collections.abc import Sequence
from copy import copy
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Literal, NotRequired, TYPE_CHECKING, TypedDict

from pandas import DataFrame

from mcf import __version__
from mcf import reporting_functions as rep

if TYPE_CHECKING:
    from mcf.mcf_main import ModifiedCausalForest
    from mcf.optpolicy_main import OptimalPolicy, OptimalPolicyVersions
    from mcf.optpolicy_tree_plot import TreeFigure


class ReportSection(TypedDict):
    """An ordered supplementary PDF section containing text, figures and tables."""

    title: str
    text: NotRequired[str]
    color: NotRequired[Literal['grey', 'blue', 'green', 'greenT', 'greenP', 'greenA',
                               'red', 'yellow']]
    tables: NotRequired[Sequence[tuple[str, DataFrame, str | None]]]
    figures: NotRequired[Sequence['TreeFigure']]


def _copy_report_tables(tables: Sequence[tuple[str, DataFrame, str | None]] | None,
                        ) -> list[tuple[str, DataFrame, str | None]]:
    """Validate supplementary table entries and isolate their DataFrame contents."""
    copied: list[tuple[str, DataFrame, str | None]] = []
    if tables is not None:
        for title, table, note in tables:
            if not isinstance(title, str) or not title.strip():
                raise ValueError('Each additional table needs a nonempty string title.')
            if not isinstance(table, DataFrame):
                raise TypeError('Each additional table must be a pandas DataFrame.')
            if note is not None and not isinstance(note, str):
                raise TypeError('An additional table note must be a string or None.')
            copied.append((title, table.copy(deep=True), note))
    return copied


def _copy_report_figure(figure: 'TreeFigure') -> 'TreeFigure':
    """Check the vector artwork required by the renderer and copy its metadata."""
    if not isinstance(figure, dict):
        raise TypeError('Each additional figure must be a TreeFigure dictionary.')
    if not isinstance(figure.get('svg'), bytes) or not figure['svg']:
        raise ValueError('Each additional figure requires nonempty SVG bytes.')
    if 'page_format' in figure and figure['page_format'] != 'A3':
        raise ValueError('An additional figure page_format, when supplied, must be \'A3\'.')
    for key in ('width', 'height'):
        dimension = figure.get(key)
        if (isinstance(dimension, bool) or not isinstance(dimension, Real)
                or not isfinite(dimension) or dimension <= 0):
            raise ValueError('Additional figure width and height must be finite and positive.')
    return figure.copy()


def _copy_report_sections(sections: Sequence[ReportSection] | None) -> list[ReportSection]:
    """Validate supplementary sections and copy their tables and figure metadata."""
    copied: list[ReportSection] = []
    colors = ('grey', 'blue', 'green', 'greenT', 'greenP', 'greenA', 'red', 'yellow')
    if sections is not None:
        for section in sections:
            if not isinstance(section, dict):
                raise TypeError('Each additional section must be a ReportSection dictionary.')
            if set(section) - {'title', 'text', 'color', 'tables', 'figures'}:
                raise ValueError('Unknown additional section field.')
            title = section.get('title')
            if not isinstance(title, str) or not title.strip():
                raise ValueError('Each additional section needs a nonempty string title.')
            text = section.get('text', '')
            if not isinstance(text, str):
                raise TypeError('Additional section text must be a string.')
            color = section.get('color', 'grey')
            if color not in colors:
                raise ValueError('Unsupported additional section color.')
            copied.append({'title': title, 'text': text, 'color': color,
                           'tables': _copy_report_tables(section.get('tables')),
                           'figures': [_copy_report_figure(figure)
                                       for figure in section.get('figures', ())]})
    return copied


class McfOptPolReport:
    """
    Summary of main specifications and results for MCF estimation and optimal policy learning.

    Parameters
    ----------
        mcf : Instance of the ModifiedCausalForest class or None, optional
            Instance supplying estimation results and descriptive analyses for the report.
            If several runs are stored, use the first effect prediction and the first analyse() run.
            For predict_different_allocations(), use the latest stored run.
            Default is None.

        mcf_sense : Instance of the ModifiedCausalForest class or None, optional
            Contains all information from sensitivity analysis needed for
            reports. The default is None.

        optpol : Instance of OptimalPolicy or OptimalPolicyVersions, or None, optional
            Instance supplying optimal-policy specifications and results for the PDF.
            For OptimalPolicy, include the evaluations stored by evaluate().
            For OptimalPolicyVersions, summarize the fitted allocation rules. Final evaluations
            returned by OptimalPolicyVersions.evaluate() are not included in the PDF; use the
            returned results dictionary and, when enabled, the separate evaluation text output.
            The default is None.

        outputpath : String, pathlib.Path, or None, optional
            Directory in which :meth:`~McfOptPolReport.report` saves the PDF.
            If None, the 'output' subdirectory of the current working directory is used.
            The directory is created if it does not exist. The default is None.

        outputfile : String, pathlib.Path, or None, optional
            Base filename of the PDF created by :meth:`~McfOptPolReport.report`.
            If None, 'Report' is used. For a supplied filename or path, only the filename
            stem is used; any directory component and the final extension are discarded.
            The final filename is '<name>_YYYY_MM_DD_HH_MM_SS.pdf'.
            The timestamp is taken when this McfOptPolReport instance is created.
            The default is None.

        additional_tables : Sequence of tuples or None, optional
            Additional result tables printed after the usual MCF and optimal-policy sections.
            Each tuple contains a title (str), a pandas DataFrame, and an explanatory note
            (str or None). The DataFrame index supplies row labels; its name supplies the index
            heading, with 'Row' used when the index has no name. Tables are copied when this
            report instance is created. All rows are printed, with wrapped cells, repeated
            headings on continuation pages, and separate panels for wide tables. Notes appear
            below their tables. This argument adds PDF content only; use the usual text-output
            functions to print the same results to text files. The default is None.

        mcf_note : String or None, optional
            Scope or context note prepended to the standard MCF section introduction.
            Ignored when no MCF instance is supplied. The default is None.

        additional_sections : Sequence of ReportSection dictionaries or None, optional
            Ordered sections printed after the standard sections and any additional_tables.
            Each dictionary requires a nonempty 'title'. Optional fields are 'text' (str),
            'color' (grey, blue, green, greenT, greenP, greenA, red or yellow), 'figures'
            (a sequence of TreeFigure dictionaries), and 'tables' (the same entries accepted
            by additional_tables). Defaults are empty text, grey, and no figures or tables.
            Each section prints its introduction, then figures, then tables, retaining the
            supplied order within each sequence. Figure dictionaries are shallow-copied;
            their SVG bytes are embedded directly. DataFrames are copied as for additional_tables.
            An optional figure 'page_format' of 'A3' requests a larger figure page; later
            tables and text sections resume the preceding report page format.
            This argument adds PDF content only. The default is None.

    Attributes
    ----------
    version : String
        Version of mcf module used to create the instance.

    <NOT-ON-API>

    gen_cfg : ReportCfg dataclass
        Parameters used to create and save reports.

    mcf_o : ModifiedCausalForest or None
        Instance supplying MCF estimation results.

    opt_o : OptimalPolicy, OptimalPolicyVersions, or None
        Instance supplying optimal-policy results.

    sens_o : ModifiedCausalForest or None
        Instance supplying sensitivity-analysis results.

    text : Dictionary
        Container for generated report text.

    additional_tables : List of tuples
        Copied additional result tables and their titles and explanatory notes.

    mcf_note : String or None
        Optional context note for the standard MCF section.

    additional_sections : List of ReportSection dictionaries
        Ordered supplementary sections with copied tables and figure metadata.

    mcf : Boolean
        True when an mcf instance was supplied, regardless of which results it contains.

    opt : Boolean
        True when an optpol instance was supplied, regardless of which results it contains.

    sens : Boolean
        True when an mcf_sense instance was supplied, regardless of which results it contains.

    iv : Boolean
        Initially False. When report() processes an MCF instance, set to whether that instance
        contains a non-None first-stage instrumental-variable model.

    </NOT-ON-API>

    """


    def __init__(self: 'McfOptPolReport', *,
                 mcf: 'ModifiedCausalForest | None' = None,
                 mcf_sense: 'ModifiedCausalForest | None' = None,
                 optpol: 'OptimalPolicy | OptimalPolicyVersions | None' = None,
                 outputpath: Path | str | None = None,
                 outputfile: Path | str | None = None,
                 additional_tables: Sequence[tuple[str, DataFrame, str | None]] | None = None,
                 mcf_note: str | None = None,
                 additional_sections: Sequence[ReportSection] | None = None,
                 ) -> None:
        self.gen_cfg = rep.ReportCfg.from_args(outputfile, outputpath)
        self.mcf_o = mcf
        self.opt_o = optpol
        self.sens_o = mcf_sense
        self.mcf = self.mcf_o is not None
        self.opt = self.opt_o is not None
        self.sens = self.sens_o is not None
        self.text = {}
        self.iv = False        # Instrumental variable estimation
        self.additional_tables = _copy_report_tables(additional_tables)
        if mcf_note is not None and not isinstance(mcf_note, str):
            raise TypeError('mcf_note must be a string or None.')
        self.mcf_note = mcf_note
        self.additional_sections = _copy_report_sections(additional_sections)

        self.version = __version__

    def report(self):
        """Create a PDF report save file to a user provided location.

        Using instances of the
        :class:`~mcf_main.ModifiedCausalForest` and
        :class:`~optpolicy_main.OptimalPolicy` or
        :class:`~optpolicy_main.OptimalPolicyVersions` classes.

        Returns
        -------
        outpath : Pathlib object
            Name and Location of file in which pdf output is saved.

        """
        mcf_o = self.mcf_o
        try:
            if self.mcf:
                self.mcf_o = copy(mcf_o)
                self.mcf_o.report = mcf_o.report.copy()
                self.iv = self.mcf_o.iv_mcf['firststage'] is not None
            # Step one: Fill the dictionaries
            rep.create_text(self)

            # Step two: Connect the text and figures save as pdf
            rep.create_pdf_file(self)
            print(f'\nReport printed: {self.gen_cfg.outfilename}\n')

            return self.gen_cfg.outfilename
        finally:
            self.mcf_o = mcf_o
