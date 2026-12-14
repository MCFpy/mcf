"""Public interface for local LLM reporting of existing MCF results.

Author: Hugo Bodory

The user first performs the desired econometric analysis, then passes the
returned prediction and/or policy-evaluation dictionaries to McfLlm.
No original MCF estimator, prediction, analysis or policy method is called
by this module. The four modules separate coordination (this file), data
extraction, prompt construction and technical model execution.

Data flow
---------
add_prediction() and add_policy() populate the instance dictionary evidence.
report() saves evidence.json, setting.txt and prompt.txt, then invokes the
selected llama.cpp backend unless dry_run=True. load_evidence() supports
replay without an estimated forest. Each report uses a fresh subdirectory
if the initial llm directory already contains files. A human must review
any generated interpretation before scientific or policy use.
"""
import inspect
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import TYPE_CHECKING, Any, Self

from .mcf_llm_backend import IncompleteGeneration, _review_headings, generate
from .mcf_llm_data import (
    extract_policy, extract_prediction, match_analysis, policy_metadata, prediction_metadata,
)
from .mcf_llm_prompt import build_prompt, json_ready, section_warnings

if TYPE_CHECKING:
    from .mcf_main import ModifiedCausalForest
    from .optpolicy_main import OptimalPolicy


type _Result = dict[str, Any]
type _OneOrMany[T] = T | list[T] | tuple[T, ...]


class McfLlm:
    """Collect statistical evidence and generate an English executive summary.

    Parameters
    ----------
    mcf : ModifiedCausalForest or None, optional
        Default forest from which prediction metadata are retrieved. The actual
        results must be supplied to add_prediction(). Not needed for policy-only
        reporting or replay. A different forest can be supplied per prediction.
    optpol : OptimalPolicy or None, optional
        Default policy instance. Evaluation results are supplied to add_policy().
        A different policy instance can be supplied per evaluation.
    outputpath : str or pathlib.Path
        Required parent directory. The class appends 'llm'; report() creates it.
    model_path : str, pathlib.Path or None, optional
        Local GGUF model file for CLI execution. If omitted, CLI checks the
        MCF_MODEL_PATH environment variable. Not used to load the server model.
    llama_path : str, pathlib.Path or None, optional
        Path to llama-cli (the executable, not its directory). CLI falls back
        to MCF_LLAMA_PATH or PATH. Not used in server mode.
    setting : str, default ''
        Economic and institutional context, units, treatment meanings, objective,
        covariates and relevant constraints. This is text, not a filename. It
        is written to setting.txt and included in the prompt.
    min_words, max_words : int, default 230, 290
        Positive lower and upper word-count targets for the complete English
        executive summary, including headings. Used in prompt and formal check.
    alpha : float, default 0.05
        Significance level for the two-sided inference labels; 0 < alpha < 1.
        The original MCF inference function supplies p-values where applicable.
    fallback_without_thinking : bool, default True
        Retry once without thinking if an explicit thinking request finishes
        without safely isolated final text. False disables the retry.
    **backend_options : keyword arguments
        Supply these settings as individual keywords. None selects the documented
        default, except for enable_thinking, whose three modes are described below.

    Other Parameters
    ----------------
    backend : {'server', 'cli'}, default 'server'
        Use a running llama.cpp HTTP server or start a local CLI process.
    server_url : str, default 'http://127.0.0.1:8080'
        Base URL of the running llama.cpp server. Loopback accepts HTTP or HTTPS. For a
        non-loopback host, supply its HTTPS URL and set allow_remote_server=True.
    allow_remote_server : bool, default False
        False or None restricts server requests to loopback. With backend='server',
        True permits transmission to the configured non-loopback HTTPS server after TLS
        certificate verification. Select an operator you trust with the entire prompt.
    threads : int or None, default None
        CLI CPU thread count. None selects the count automatically.
    context : int or None, default None
        Context window in tokens. None requests automatic sizing or discovery.
    max_tokens : int, default 900
        Total generation limit, including thinking and the final response.
    timeout : float, default 3600
        Backend timeout in seconds.
    tokenization_timeout : float, default 60
        Timeout in seconds for the prompt-token count.
    total_timeout : float or None, default None
        Optional overall time budget in seconds, shared with a fallback attempt.
    gpu_layers : int, default 0
        Number of model layers to offload with the CLI. Zero selects CPU execution.
    enable_thinking : bool or None, default False
        True requests thinking, False disables it, and None uses the model default.
    reasoning_budget : int or None, default None
        CLI thinking-token budget. With thinking enabled explicitly, None sets the
        budget to half of max_tokens, rounded down. An explicit value must be in
        the range from zero through max_tokens minus one. A fallback disables
        thinking and removes this budget.
    temperature : float, default 0.0
        Nonnegative sampling temperature passed to the selected backend.

    Attributes
    ----------
    mcf, optpol : object or None
        References to the supplied instances, not independent copies.
    outputpath : pathlib.Path
        Parent llm directory. last_outputpath identifies the actual report folder.
    last_outputpath : pathlib.Path or None
        Most recent report folder, initially None.
    model_path, llama_path : str, pathlib.Path or None
        Stored executable and model locations.
    setting : str
        Application context.
    backend_options : dict
        Extra user options captured by ``**backend_options``.
    min_words, max_words : int
        Report length targets.
    alpha : float
        Significance level.
    evidence : dict
        Mapping from unique automatic or optional user labels to dictionaries
        containing extracted results. Each instance has its own dictionary.

    Notes
    -----
    With the API defaults, ``report()`` requests generation from the loopback server. The
    example ``mcf_optpol_combined_llm.py`` selects the local CLI and sets ``LLM_DRY_RUN=True``
    so its first run only prepares files. For any backend, ``report(dry_run=True)`` saves
    prompt.txt locally for inspection before deciding whether to generate a summary.

    On a server run, the full prompt contains the supplied setting, result labels and the
    extracted numerical evidence selected for the summary. The server receives it first for
    tokenisation and again for generation if the context check passes. HTTPS encrypts the
    connection. The operator can read, log, retain or reuse the prompt and response.

    The public API documentation is generated from this class docstring and
    the public method docstrings in ``mcf/mcf_llm.py``. Backend execution is
    implemented in ``mcf/mcf_llm_backend.py``.

    Ordinary discrete treatments are supported. Other MCF designs are explicitly
    rejected until their extraction has been validated. New predictions and evaluations
    retain their matching metadata. Older results may require a caller-supplied snapshot.
    Formal report checks do not establish scientific accuracy.
    """

    def __init__(self, *, mcf: 'ModifiedCausalForest | None' = None,
                 optpol: 'OptimalPolicy | None' = None, outputpath: str | Path,
                 model_path: str | Path | None = None, llama_path: str | Path | None = None,
                 setting: str | None = '', min_words: int | None = 230,
                 max_words: int | None = 290, alpha: float | None = 0.05,
                 fallback_without_thinking: bool | None = True, **backend_options: Any) -> None:
        """Configure a reporter without executing the estimator or the language model."""
        min_words = 230 if min_words is None else min_words
        max_words = 290 if max_words is None else max_words
        alpha = 0.05 if alpha is None else alpha
        setting = '' if setting is None else setting
        if fallback_without_thinking is None:
            fallback_without_thinking = True
        if (any(isinstance(limit, bool) or not isinstance(limit, int)
                for limit in (min_words, max_words)) or not 0 < min_words <= max_words):
            raise ValueError('Require positive integer min_words <= max_words.')
        if not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
            raise ValueError('alpha must be between zero and one.')
        if not isinstance(setting, str):
            raise TypeError('setting must be text.')
        if not isinstance(fallback_without_thinking, bool):
            raise TypeError('fallback_without_thinking must be bool.')

        signature = inspect.signature(generate)
        signature.bind(llama_path, model_path, None, None, **backend_options)
        self.backend_options = {
            name: signature.parameters[name].default if value is None and name != 'enable_thinking'
            else value for name, value in backend_options.items()
        }
        self.mcf, self.optpol = mcf, optpol
        self.outputpath = Path(outputpath) / 'llm'
        self.last_outputpath: Path | None = None
        self.model_path, self.llama_path = model_path, llama_path
        self.setting = setting
        self.min_words, self.max_words, self.alpha = min_words, max_words, alpha
        self.fallback_without_thinking = fallback_without_thinking
        self.evidence: dict[str, _Result] = {}

    @staticmethod
    def prediction_metadata(mcf: 'ModifiedCausalForest') -> _Result:
        """Capture the small configuration snapshot needed for later extraction.

        Parameters
        ----------
        mcf : ModifiedCausalForest
            Forest immediately after the prediction whose results are to be saved.

        Returns
        -------
        dict
            Outcome and treatment ordering, quantile grid, GATE reference convention
            and weighting indicator. No forest training or prediction is performed.
        """
        return prediction_metadata(mcf)

    @staticmethod
    def policy_metadata(optpol: 'OptimalPolicy') -> _Result:
        """Capture the policy configuration immediately after evaluation.

        Parameters
        ----------
        optpol : OptimalPolicy
            Policy instance corresponding to the evaluation results.

        Returns
        -------
        dict
            Treatment ordering, selected restrictions/costs, method, fairness flag
            and the stored training rule. No solve, allocate or evaluate call occurs.
        """
        return policy_metadata(optpol)

    def _label(self, label: str | None, prefix: str, pending: dict[str, _Result]) -> str:
        """Choose an unused label across existing evidence and the current batch."""
        if label is not None:
            if not isinstance(label, str) or not label.strip():
                raise ValueError('label must be a nonempty string.')
            if label in self.evidence or label in pending:
                raise ValueError(f'Evidence label already exists: {label!r}.')
            return label
        index = 1
        while f'{prefix} {index}' in self.evidence or f'{prefix} {index}' in pending:
            index += 1
        return f'{prefix} {index}'

    @staticmethod
    def _items[Item](value: _OneOrMany[Item], n: int, name: str) -> list[Item] | tuple[Item, ...]:
        """Align a scalar option or a sequence of per-result options with a batch."""
        if isinstance(value, (list, tuple)):
            if len(value) != n:
                raise ValueError(f'{name} must have one entry per result.')
            return value
        return [value] * n

    def add_prediction(self, label: _OneOrMany[str | None] | _OneOrMany[_Result] = None,
                       results: _OneOrMany[_Result] | None = None, *,
                       mcf: '_OneOrMany[ModifiedCausalForest | None]' = None,
                       analysis: _OneOrMany[_Result | None] = None,
                       metadata: _OneOrMany[_Result | None] = None) -> None:
        """Extract existing MCF prediction results and optional post-estimation tables.

        Parameters
        ----------
        label : str, list of str or None, optional
            Technical identifier(s). By default labels are generated automatically.
            For backward compatibility, the old positional call (label, results)
            remains valid; passing a dictionary alone is also accepted.
        results : dict or list of dict
            Return value(s) of ModifiedCausalForest.predict(). A batch allows more
            than one prediction to be collected into a single summary.
        mcf : ModifiedCausalForest, list or None, optional
            Forest(s) corresponding to the results. None uses self.mcf.
        analysis : dict, list or None, optional
            Matching entries from mcf.report['analyse_list']; None attempts automatic
            retrieval using a unique count/rounded-mean compatibility check. This
            is not proof of identical samples. Ambiguous tables are omitted with a
            warning. Explicit selection is available. analyse() is never called here.
        metadata : dict, list or None, optional
            Configuration snapshot(s) from prediction_metadata(), captured directly
            after the corresponding prediction. By default, use the snapshot saved in the
            prediction result. Older predictions may require an explicit matching snapshot.
            Explicit metadata take precedence and must describe this prediction.

        Returns
        -------
        None
            Adds one evidence block per result to self.evidence. A failed batch
            restores the previous evidence mapping.

        Notes
        -----
        Only supplied results are interpreted. Merely calling predict() does not
        register them. Existing MCF methods are not intercepted or modified.
        """
        if results is None and isinstance(label, (dict, list, tuple)):
            results, label = label, None
        if isinstance(results, (list, tuple)):
            if label is not None and not isinstance(label, (list, tuple)):
                raise ValueError('For multiple predictions omit label or supply a list of labels.')
        else:
            results = [results]
        n = len(results)
        if not n:
            raise ValueError('Provide at least one prediction.')
        pending = {}
        for item, lab, obj, entry, meta in zip(results, self._items(label, n, 'label'),
                self._items(mcf, n, 'mcf'), self._items(analysis, n, 'analysis'),
                self._items(metadata, n, 'metadata'), strict=True):
            if not isinstance(item, dict):
                raise TypeError('Each prediction result must be a dictionary.')
            obj = self.mcf if obj is None else obj
            if obj is None:
                raise ValueError('Provide a fitted MCF object.')
            key = self._label(lab, 'MCF prediction', pending)
            data = extract_prediction(obj, item, metadata=meta, alpha=self.alpha)
            automatic = entry is None
            if automatic:
                entry = match_analysis(obj, item)
            if entry is not None and not isinstance(entry, dict):
                raise TypeError('Each analysis entry must be a dictionary or None.')
            tables = None if entry is None else entry.get('knn_table')
            if tables is not None:
                # Preserve the table orientation and the precision available from MCF.
                data['clusters'] = {
                    name: (table.to_dict(orient='split') if hasattr(table, 'columns') else table)
                    for name, table in tables.items()
                }
                if automatic:
                    data['cluster_match_note'] = (
                        'Unique compatible counts and rounded IATE means; identity not proven.')
                else:
                    data['cluster_match_note'] = 'Analysis entry supplied explicitly by caller.'
            elif automatic and any(rec.get('knn_table') is not None
                                   for rec in obj.report.get('analyse_list', [])):
                data['cluster_match_note'] = (
                    'Available cluster analysis could not be matched uniquely; omitted.')
            pending[key] = deepcopy(data)
        self.evidence.update(pending)

    def add_policy(self, label: _OneOrMany[str | None] | _OneOrMany[_Result] = None,
                   evaluation: _OneOrMany[_Result] | None = None,
                   allocation_inference: _OneOrMany[_Result | None] = None, *,
                   optpol: '_OneOrMany[OptimalPolicy | None]' = None,
                   metadata: _OneOrMany[_Result | None] = None,
                   allocation_mcf: '_OneOrMany[ModifiedCausalForest | None]' = None,
                   allocation_matches: _OneOrMany[bool | None] = None) -> None:
        """Collect one or several existing Optimal Policy evaluations.

        Parameters
        ----------
        label : str, list of str or None, optional
            Optional identifiers; automatic unique labels are the default.
            Old positional (label, evaluation, allocation_inference) is supported.
        evaluation : dict or list of dict
            Return value(s) of OptimalPolicy.evaluate(), containing results_dic.
        allocation_inference : dict, list of dict or None, optional
            Return value(s) of ModifiedCausalForest.predict_different_allocations().
            Its alloc_df contains estimated average potential outcomes and contrasts
            and estimated sampling variances, not variances of individual outcomes.
            No additional MCF inference method is called here.
        optpol : OptimalPolicy, list or None, optional
            Matching policy object(s); None uses self.optpol.
        metadata : dict, list or None, optional
            Matching policy configuration snapshot(s). By default, use the snapshot saved
            with each evaluation. For older results, use policy_metadata() at evaluation
            time. Explicit metadata take precedence and must describe this evaluation.
        allocation_mcf : ModifiedCausalForest, list or None, optional
            Forest(s) that produced optional allocation inference; used to retrieve
            original reporting notes. None uses self.mcf.
        allocation_matches : bool, list or None, optional
            True means caller confirms same population and allocation inputs;
            False means different; None means unverified. Count checks can identify
            contradictions, but neither counts nor labels prove identical rows.

        Returns
        -------
        None
            Stores separate descriptive policy score values and inferential contrasts.
            Failed batches are rolled back.

        Notes
        -----
        Statistical significance must not be transferred between score-based gains
        and the separate estimated average potential outcome contrasts. The caller
        is responsible for correct allocation rows, evaluation sample and forest.
        """
        if evaluation is None and isinstance(label, (dict, list, tuple)):
            evaluation, label = label, None
        if isinstance(evaluation, (list, tuple)):
            if label is not None and not isinstance(label, (list, tuple)):
                raise ValueError('For multiple evaluations omit label or supply a list of labels.')
            if (allocation_inference is not None
                    and not isinstance(allocation_inference, (list, tuple))):
                raise ValueError('Supply a separate inference result (or None) per evaluation.')
        else:
            evaluation = [evaluation]
        n = len(evaluation)
        if not n:
            raise ValueError('Provide at least one evaluation.')
        pending = {}
        for item, lab, inf, obj, meta, forest, matches in zip(evaluation,
                self._items(label, n, 'label'),
                self._items(allocation_inference, n, 'allocation_inference'),
                self._items(optpol, n, 'optpol'), self._items(metadata, n, 'metadata'),
                self._items(allocation_mcf, n, 'allocation_mcf'),
                self._items(allocation_matches, n, 'allocation_matches'), strict=True):
            if not isinstance(item, dict):
                raise TypeError('Each policy evaluation must be a dictionary.')
            obj = self.optpol if obj is None else obj
            if obj is None:
                raise ValueError('Provide an OptimalPolicy object.')
            if matches is not None and not isinstance(matches, bool):
                raise TypeError('allocation_matches must be bool or None for each evaluation.')
            key = self._label(lab, 'Optimal Policy evaluation', pending)
            forest = self.mcf if forest is None else forest
            pending[key] = deepcopy(extract_policy(obj, item, inf, alpha=self.alpha,
                                    metadata=meta, allocation_mcf=forest,
                                    allocation_matches=matches))
        self.evidence.update(pending)

    def load_evidence(self, path: str | Path) -> Self:
        """Reload previously extracted statistical results for a replay.

        Parameters
        ----------
        path : str or pathlib.Path
            UTF-8 evidence.json from an earlier reporting run.

        Returns
        -------
        McfLlm
            The instance itself, allowing chained calls. Its evidence attribute is
            replaced, not merged with the previous dictionary.

        Notes
        -----
        The user must supply the matching setting. If p-values are available, labels
        are adjusted to the requested alpha. Older evidence with labels but no
        p-values cannot be reinterpreted at a different alpha without re-extraction.
        Only basic structure is checked; this is not scientific validation.
        """
        evidence = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError('Expected a nonempty mapping of evidence blocks.')
        for label, block in evidence.items():
            if not label.strip() or not isinstance(block, dict):
                raise ValueError('Each named evidence block must be a dictionary.')
            metadata = block.get('prediction_metadata', {})
            if not isinstance(metadata, dict):
                raise ValueError(f'Invalid prediction metadata in {label!r}.')
            source_alpha = block.get('significance_level', metadata.get('significance_level', 0.05))
            if not isinstance(source_alpha, (int, float)) or not 0 < source_alpha < 1:
                raise ValueError(f'Invalid significance level in {label!r}.')
            for field in ('effects', 'allocation_inference'):
                rows = block.get(field, [])
                if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                    raise ValueError(f'Expected a list of {field} rows in {label!r}.')
                for row in rows:
                    if 'p_value' not in row:
                        if source_alpha != self.alpha:
                            raise ValueError('Saved evidence has no p-values for the requested '
                                             'significance level; re-extract or use the old alpha.')
                        continue
                    p_value = row['p_value']
                    if p_value is None:
                        row['significance'] = 'unknown'
                    elif (isinstance(p_value, bool) or not isinstance(p_value, (float, int))
                          or not 0 <= p_value <= 1):
                        raise ValueError(f'Invalid saved p-value in {label!r} ({field}).')
                    else:
                        row['significance'] = ('significant' if p_value < self.alpha
                                               else 'not significant')
            if 'significance_level' in block or ('prediction_metadata' not in block
                                                  and source_alpha != self.alpha):
                block['significance_level'] = self.alpha
            if 'prediction_metadata' in block:
                metadata['significance_level'] = self.alpha
        self.evidence = evidence
        return self

    def _generate_with_recovery(self, prompt: Path, folder: Path
                                ) -> tuple[str | None, list[_Result]]:
        """Run generation and retry incomplete explicit thinking once, within its time budget."""
        options = self.backend_options.copy()
        requested = options.get('enable_thinking', False)
        attempts = []
        start = perf_counter()
        total_timeout = options.get('total_timeout')
        for attempt in range(2):
            attempt_start = perf_counter()
            if attempt and total_timeout is not None:
                remaining = total_timeout - (attempt_start - start)
                if remaining <= 0:
                    return None, attempts
                options['total_timeout'] = remaining
            record = {'thinking': options.get('enable_thinking', False),
                      'max_tokens': options.get('max_tokens', 900)}
            attempts.append(record)
            try:
                answer = generate(self.llama_path, self.model_path, prompt, folder, **options)
            except (IncompleteGeneration, TimeoutError) as exc:
                timed_out = isinstance(exc, TimeoutError)
                record.update(status='timeout' if timed_out else 'incomplete', error=str(exc),
                              elapsed_seconds=round(perf_counter() - attempt_start, 2))
                if timed_out and requested is not True:
                    raise
                # An expired server call may still be running. Never resubmit it automatically.
                if (attempt or timed_out or requested is not True
                        or not self.fallback_without_thinking):
                    return None, attempts
                if total_timeout is not None and perf_counter() - start >= total_timeout:
                    return None, attempts

                archive = folder / 'thinking_attempt'
                archive.mkdir()
                for name in ('llama_stdout.txt', 'llama_stderr.txt', 'llm_runtime.json',
                             'incomplete_response.txt'):
                    path = folder / name
                    if path.exists():
                        path.replace(archive / name)
                record['diagnostics'] = 'thinking_attempt/'
                diagnostics = archive / 'attempt.json'
                diagnostics.write_text(json.dumps(record, indent=2), encoding='utf-8')
                options['enable_thinking'] = False
                options.pop('reasoning_budget', None)
                options['max_tokens'] = min(record['max_tokens'], 900)
                print('WARNING: Thinking produced no complete answer. Retrying without thinking.',
                      flush=True)
            else:
                record.update(status='answer_returned',
                              elapsed_seconds=round(perf_counter() - attempt_start, 2))
                return answer, attempts
        return None, attempts

    def report(self, *, dry_run: bool | None = False) -> Path | str | None:
        """Write evidence and prompt, optionally generate a summary.

        Parameters
        ----------
        dry_run : bool, default False
            True writes evidence.json, setting.txt and prompt.txt locally and returns the
            prompt path before contacting a backend. Inspect this file to see exactly what
            would be sent. False or omission requests generation. The combined example
            explicitly selects True. Subsequent runs use a fresh directory when llm/ is nonempty.

        Returns
        -------
        pathlib.Path or str or None
            Prompt path on dry run; final summary on success; None if no
            complete response is available after controlled recovery.

        Notes
        -----
        With ``backend='server'``, ``report()`` and ``report(dry_run=False)`` send the full
        prompt to ``/tokenize``. If the context check passes, ``/v1/chat/completions`` receives
        it again for generation. For a non-loopback destination the caller must supply an
        HTTPS ``server_url`` and ``allow_remote_server=True``. The setting and evidence in the
        prompt are disclosed at tokenisation, even if generation subsequently fails.
        TLS protects the connection. The server operator can log, retain or reuse the content.

        A model can misstate an estimate, its uncertainty or the policy comparison.
        Check the draft against the saved evidence before sharing it. A server can also
        return oversized replies that consume memory or disk, or control characters that
        affect terminal display. Use a trusted server for remote generation.

        On successful generation, review_status.json records formal checks and requires human
        review. The returned text and executive_summary.txt carry an experimental LLM notice
        on each recognised heading. A draft without a recognised heading starts with the notice
        on its own line. The word count excludes these notices, and missing headings remain
        formal warnings. Incomplete generation is recorded. Configuration failures and
        interruptions still raise. CLI exit status alone does not establish completion.
        last_outputpath identifies the actual output directory.
        """
        if dry_run is not None and not isinstance(dry_run, bool):
            raise TypeError('dry_run must be bool or None.')
        if not self.evidence:
            raise ValueError('Add prediction or policy results first.')
        evidence = json_ready(self.evidence)
        saved = json.dumps(evidence, indent=2, allow_nan=False)
        prompt_text = build_prompt(evidence, self.setting, min_words=self.min_words,
                                   max_words=self.max_words, alpha=self.alpha)

        folder = self.outputpath
        folder.mkdir(parents=True, exist_ok=True)
        # Two processes can both observe an empty directory. Creating evidence.json exclusively
        # reserves the first run, while mkdtemp reserves a unique directory for every later run.
        use_subfolder = any(folder.iterdir())
        if not use_subfolder:
            try:
                stream = (folder / 'evidence.json').open('x', encoding='utf-8')
            except FileExistsError:
                use_subfolder = True
            else:
                with stream:
                    stream.write(saved)
        if use_subfolder:
            prefix = datetime.now().strftime('run_%Y%m%d_%H%M%S_')
            folder = Path(mkdtemp(prefix=prefix, dir=self.outputpath))
            (folder / 'evidence.json').write_text(saved, encoding='utf-8')
        self.last_outputpath = folder
        (folder / 'setting.txt').write_text(self.setting, encoding='utf-8')
        prompt = folder / 'prompt.txt'
        prompt.write_text(prompt_text, encoding='utf-8')
        print('LLM output:', folder, flush=True)
        if dry_run:
            return prompt
        status_path = folder / 'review_status.json'
        try:
            answer, attempts = self._generate_with_recovery(prompt, folder)
        except (Exception, KeyboardInterrupt) as exc:
            status = {'status': 'generation_failed', 'error': str(exc)}
            status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
            raise
        if answer is None:
            status = {'status': 'generation_incomplete', 'attempts': attempts,
                      'note': 'No complete summary; evidence is retained.'}
            status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
            print('WARNING: No complete executive summary; see review_status.json.', flush=True)
            return None

        model_text = _review_headings(answer, include=False)
        words = len(model_text.split())
        flags = section_warnings(model_text, evidence)
        if len(attempts) > 1:
            flags.append('Thinking attempt incomplete; summary generated without thinking.')
        if not self.min_words <= words <= self.max_words:
            flags.append(f'Word count outside target range ({self.min_words}–{self.max_words}).')
        if not model_text.strip():
            flags.append('Empty response.')
        if self.backend_options.get('backend', 'server') == 'cli':
            flags.append('CLI termination does not verify EOS versus the output-token limit; '
                         'check completeness.')
        status = {'status': 'human_review_required', 'word_count': words, 'formal_warnings': flags,
                  'attempts': attempts,
                  'note': 'Formal checks do not establish scientific accuracy.'}
        status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        return answer
