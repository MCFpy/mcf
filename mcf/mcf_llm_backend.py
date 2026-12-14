"""Execute a local language model through llama.cpp without changing MCF.

Author: Hugo Bodory

The backend receives the prompt file and returns the generated executive
summary as text. It does not read the raw data or perform econometric
calculations. The dispatcher generate() selects one of two adapters:

CLI: start llama-cli as a child process, load the local GGUF model, stream
lines of output and save the summary, diagnostic streams and runtime data.
Server: communicate with a separately started llama-server, normally at the
IPv4 loopback address 127.0.0.1:8080. The model is loaded by that server.

Both adapters require a compatible locally installed executable and model;
this module downloads neither. Both save executive_summary.txt and
llm_runtime.json on successful generation. CLI-specific diagnostic files
are also retained. Backend option names are validated by McfLlm and values
are checked by generate(). Server remains the default. Local CPU operation
is the safe initial configuration. GPU layers, thread counts, context size,
thinking mode and timeout parameters can be configured where supported.

Notes
-----
The CLI parser depends on the llama.cpp output format. It cannot establish
whether a zero exit code means natural completion or token-limit truncation.
Line-based streaming may not show text token by token. The server uses raw
prompt tokenization plus a reserve for chat-template overhead; the reserve
is not an exact template-token count. Model metadata describes advertised
context capacity, not available RAM/VRAM. Strict total timeout for server
mode limits caller waiting; the server may continue its generation after
cancellation. CPU/GPU and Spyder compatibility must be verified for the
actual executable/model/environment. Technical success does not establish
scientific accuracy. Remote servers receive the full prompt and require
allow_remote_server=True and a certificate-verified HTTPS connection.
"""
from email.message import Message
from http.client import HTTPConnection, HTTPResponse
from ipaddress import IPv6Address, ip_address
import json
import os
from pathlib import Path
import queue
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time
from typing import Any, BinaryIO
from urllib.error import URLError
import urllib.request
from urllib.parse import urlsplit


# Loopback refers to the same computer for each user. Port 8080 is a
# service identifier and can be overridden.
DEFAULT_SERVER = 'http://127.0.0.1:8080'
# Additional token budget for chat-template overhead (not exact tokenization).
RESERVE = 256


class IncompleteGeneration(RuntimeError):
    """A completed generation request did not yield safely isolated final text."""


def default_threads() -> int:
    """Select a conservative CPU thread count for local CLI inference.

    Returns
    -------
    int
        At least one and at most 16 logical processors available to the process
        (respecting affinity where supported). The result is a safe starting
        point, not necessarily the performance-optimal number of threads.

    Notes
    -----
    Logical processors can outnumber physical cores. Memory bandwidth can be
    more limiting than the core count. Server threads are configured when
    starting the server, not through this helper.
    """
    count = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    if hasattr(os, 'sched_getaffinity'):
        count = min(count, len(os.sched_getaffinity(0)))
    return max(1, min(16, count))


def gguf_context(path: str | Path, *, deadline: float | None = None) -> int | None:
    """Read advertised context capacity from a local GGUF file header.

    Parameters
    ----------
    path : str or pathlib.Path
        Local GGUF model file, version 2 or 3, little-endian representation.
    deadline : float or None, default None
        Optional monotonic deadline shared with tokenization and generation.

    Returns
    -------
    int or None
        Architecture-specific context_length metadata, if recognized. None
        means the format/value could not be read. The function does not load
        model tensors into RAM or attempt generation.

    Notes
    -----
    The metadata format contains length-prefixed strings, type identifiers and
    arrays. Only the small context metadata is required; other bytes are skipped.
    The advertised maximum does not establish an affordable context size on
    this machine. Unrecognized formats fall back to explicit/default budgets.
    """
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        with Path(path).open('rb') as f:
            # Use file size to bound metadata skips and avoid reading outside the file.
            limit = Path(path).stat().st_size

            def read(n: int) -> bytes:
                data = f.read(n)
                if len(data) != n:
                    raise ValueError('Truncated GGUF')
                return data

            def uint(n: int) -> int:
                return int.from_bytes(read(n), 'little')

            def skip(n: int) -> None:
                if n < 0 or f.tell() + n > limit:
                    raise ValueError('Invalid GGUF metadata length')
                f.seek(n, 1)

            def string() -> str:
                n = uint(8)
                if n > 1_000_000:
                    raise ValueError('Unexpected GGUF string length')
                return read(n).decode('utf-8')

            if read(4) != b'GGUF' or uint(4) not in (2, 3):
                return None
            uint(8)  # tensor count
            count = uint(8)
            if count > 100_000:
                return None
            architecture, contexts = None, {}
            for _ in range(count):
                if deadline is not None:
                    _remaining(deadline, float('inf'))
                key, typ = string(), uint(4)
                if typ == 8:
                    # Context key is architecture-specific, e.g. qwen*.context_length.
                    if key == 'general.architecture':
                        architecture = string()
                    else:
                        skip(uint(8))
                # Metadata arrays include an element type and length; skip irrelevant data.
                elif typ == 9:
                    subtype, n = uint(4), uint(8)
                    if subtype == 8:
                        if n > 10_000_000:
                            return None
                        for i in range(n):
                            if deadline is not None and i % 1024 == 0:
                                _remaining(deadline, float('inf'))
                            skip(uint(8))
                    elif subtype in sizes:
                        skip(n * sizes[subtype])
                    else:
                        return None
                elif typ in sizes:
                    # Keep only context-length values in the expected integer representations.
                    if key.endswith('.context_length') and typ in (4, 10):
                        contexts[key] = uint(sizes[typ])
                    else:
                        skip(sizes[typ])
                else:
                    return None
                if architecture is not None:
                    context_length = contexts.get(architecture + '.context_length')
                    if context_length is not None:
                        return context_length
            return None
    except TimeoutError:
        raise
    except (OSError, ValueError, UnicodeError, OverflowError):
        return None


def _remaining(deadline: float | None, phase_timeout: float) -> float:
    """Limit a blocking operation to the time left in the overall request."""
    if deadline is None:
        return phase_timeout
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeoutError('LLM request exceeded total_timeout.')
    return min(remaining, phase_timeout)


def _budget(count: int, context: int, max_tokens: int) -> None:
    """Check that the prompt, requested output and template reserve fit the context.

    The prompt count is measured in tokens or conservatively estimated from UTF-8 bytes.
    The reserve allows for model-specific chat template and special tokens.
    """
    if count + max_tokens + RESERVE > context:
        raise ValueError(f'Prompt budget exceeded: {count} + {max_tokens} + {RESERVE} '
                         f'> {context}. Increase context or reduce evidence.')


_REVIEW_NOTICE = 'EXPERIMENTAL LLM OUTPUT — VERIFY RESULTS AND INTERPRETATIONS BEFORE SHARING'
_SECTION_LINE = re.compile(
    r'^(?P<prefix>[ \t]*(?:#{1,6}[ \t]+)?[*_]{0,3})'
    r'(?P<title>Cluster analysis|Treatment effects|Optimal policy and recommendations)'
    r'(?: — ' + re.escape(_REVIEW_NOTICE) + r')?'
    r'(?P<suffix>[:*_ \t]*)(?=\r?$)', re.IGNORECASE | re.MULTILINE)


def _review_headings(text: str, *, include: bool = True) -> str:
    """Add or remove the standard review label on standalone summary headings."""
    if not include:
        text = text.removeprefix(_REVIEW_NOTICE + '\n\n')
    suffix = ' — ' + _REVIEW_NOTICE if include else ''
    return _SECTION_LINE.sub(r'\g<prefix>\g<title>' + suffix + r'\g<suffix>', text)


def _review_summary(text: str) -> str:
    """Apply the review notice to every complete answer, including one without headings."""
    text = _review_headings(text, include=False)
    if _SECTION_LINE.search(text):
        return _review_headings(text)
    return _REVIEW_NOTICE + '\n\n' + text


_REASONING_TAGS = re.compile(r'(<think>|</think>|\[Start thinking\]|\[End thinking\])')


def _answer_line(line: str, thinking: bool) -> tuple[str, bool, int]:
    """Separate marked reasoning and answer text, including when both share a line."""
    parts = []
    hidden = 0
    fragments = _REASONING_TAGS.split(line)
    for i, fragment in enumerate(fragments):
        if i % 2:
            opening = fragment in ('<think>', '[Start thinking]')
            if opening == thinking:
                raise IncompleteGeneration('Cannot isolate final text: unmatched reasoning marker.')
            thinking = opening
        elif thinking:
            hidden += len(fragment)
        else:
            parts.append(fragment)
    return ''.join(parts), thinking, hidden


def _prompt_echo(line: str, expected: str) -> tuple[bool, bool]:
    """Match an exact prompt line or the nonempty prefix in a truncated CLI echo."""
    if line == expected:
        return True, False
    if line.endswith('(truncated)'):
        prefix = line.removesuffix('(truncated)').rstrip()
        prefix = prefix.removesuffix('...').removesuffix('…').rstrip()
        if prefix and expected.startswith(prefix):
            return True, True
        # llama-cli clips the echo by bytes. The cut may split a UTF-8 character.
        if prefix.endswith('\ufffd'):
            intact = prefix[:-1]
            if (expected.startswith(intact) and len(expected) > len(intact)
                    and not expected[len(intact)].isascii()):
                return True, True
    return False, False


def _save(folder: Path, answer: str, metrics: dict[str, Any]) -> None:
    """Save the generated summary and JSON runtime metrics in the report folder."""
    (folder / 'executive_summary.txt').write_text(answer, encoding='utf-8')
    (folder / 'llm_runtime.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')


def _cli_paths(llama_path: str | Path | None,
               model_path: str | Path | None) -> tuple[Path, Path]:
    """Locate the local CLI executable and model file.

    Parameters
    ----------
    llama_path, model_path : str, pathlib.Path or None
        Explicit paths, or None to use MCF_LLAMA_PATH and MCF_MODEL_PATH.
        For the executable, PATH is also searched if necessary.

    Returns
    -------
    tuple of pathlib.Path
        Absolute paths to the executable and model.

    Raises
    ------
    ValueError
        Required path not specified and not discoverable.
    FileNotFoundError
        A selected path does not name an existing file.
    """
    exe = llama_path or os.environ.get('MCF_LLAMA_PATH') or shutil.which('llama-cli')
    model = model_path or os.environ.get('MCF_MODEL_PATH')
    if not exe or not model:
        raise ValueError('CLI needs llama_path and model_path '
                         '(or MCF_LLAMA_PATH and MCF_MODEL_PATH).')
    exe, model = Path(exe).resolve(), Path(model).resolve()
    for p in (exe, model):
        if not p.is_file():
            raise FileNotFoundError(p)
    return exe, model


def _cli_count(exe: Path, model: Path, prompt: Path, timeout: float,
               env: dict[str, str]) -> tuple[int, str]:
    """Estimate the raw prompt-token requirement in CLI mode.

    Parameters
    ----------
    exe, model, prompt : pathlib.Path
        Resolved CLI executable, GGUF file and prompt file.
    timeout : float
        Maximum wait in seconds for the optional tokenizer subprocess.
    env : dict
        Environment passed to the child process.

    Returns
    -------
    tuple of int and str
        Token count and method label if the sibling llama-tokenize executable
        returns the expected ID-list format; otherwise file size in UTF-8 bytes
        and a label explicitly stating that this is a conservative byte bound.

    Notes
    -----
    The byte bound may reject inputs that would actually fit. It is not a
    measured token count, and template expansion is covered only by a reserve.
    """
    # If a sibling tokenizer is shipped with the binary, try it first.
    tokenizer = exe.with_name('llama-tokenize' + exe.suffix)
    if tokenizer.is_file():
        try:
            args = [str(tokenizer), '-m', str(model), '-f', str(prompt), '--ids', '--no-escape']
            result = subprocess.run(args, capture_output=True, encoding='utf-8', errors='replace',
                                    timeout=timeout, env=env, check=True)
            for line in reversed(result.stdout.splitlines()):
                if re.fullmatch(r'\[\s*\d+(?:\s*,\s*\d+)*\s*\]', line.strip()):
                    return len(json.loads(line)), 'llama-tokenize (raw prompt)'
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return prompt.stat().st_size, 'conservative UTF-8 byte bound (not token count)'


def generate_cli(llama_path: str | Path | None, model_path: str | Path | None,
                 prompt_path: str | Path, outputpath: str | Path, *, threads: int | None = None,
                 context: int | None = None, max_tokens: int = 900, timeout: float = 3600,
                 tokenization_timeout: float = 60, total_timeout: float | None = None,
                 gpu_layers: int = 0, enable_thinking: bool | None = False,
                 temperature: float = 0.0, reasoning_budget: int | None = None) -> str:
    """Run a local llama-cli subprocess, isolate and stream generated text.

    Parameters
    ----------
    llama_path, model_path : str, pathlib.Path or None
        CLI executable and local GGUF model paths, or environment-variable
        fallbacks. Ignored for server execution, since its model is already loaded.
    prompt_path : str or pathlib.Path
        UTF-8 prompt file produced by McfLlm.report().
    outputpath : str or pathlib.Path
        Output directory for the generated text and diagnostics.
    threads : int or None, default None
        Threads for generation and prompt processing. None uses default_threads().
    context : int or None, default None
        Context budget in tokens. If omitted, attempt automatic detection;
        the strategy is backend-specific. Explicit values must fit model or
        server metadata where it is available.
    max_tokens : int, default 900
        Maximum generated tokens, not words. Thinking tokens may use this budget.
    timeout : float, default 3600
        CLI generation subprocess deadline or server blocking HTTP timeout.
    tokenization_timeout : float, default 60
        Separate timeout for tokenization (and server context discovery).
    total_timeout : float or None, default None
        Elapsed deadline in seconds for context discovery, prompt tokenization
        and generation. Phase-specific timeouts also apply. A request already
        running on the server may continue after the caller returns.
    enable_thinking : bool or None, default False
        Request disabled/enabled reasoning, or None to use model default.
        Compatibility depends on the model, chat template and llama.cpp build.
    temperature : float, default 0.0
        Nonnegative generation temperature; zero is deterministic sampling
        intent, not a guarantee of bitwise reproducibility across hardware.
    gpu_layers : int, default 0
        Number of model layers to offload to a supported GPU; zero is CPU-only.
    reasoning_budget : int or None, default None
        CLI reasoning-token limit in [0, max_tokens). Defaults to half of max_tokens
        when enable_thinking is True. An explicit limit requires True or None.

    Returns
    -------
    str
        Isolated answer text. On success writes executive_summary.txt and
        llm_runtime.json, plus llama_stdout.txt and llama_stderr.txt diagnostics.

    Raises
    ------
    ValueError
        Invalid model/context budget or missing configuration.
    TimeoutError
        Generation did not complete before the configured deadline.
    RuntimeError
        CLI failure or answer could not be safely isolated.

    Notes
    -----
    Automatic context uses the model header and a conservative budget, initially
    16,384 tokens, rising as needed up to 32,768 and limited by the advertised
    context. If metadata cannot be detected, default is 16,384. Model capacity
    is not available memory. CLI output framing is format dependent; preserve
    raw files and fail rather than silently treat unrecognized text as summary.
    A reader thread transfers lines to a queue, which permits timeouts and user
    interruptions. Output is displayed line by line, not necessarily token by
    token. A successful exit does not establish completion versus truncation.
    """
    deadline = None if total_timeout is None else time.perf_counter() + total_timeout
    # Reserve generation capacity for the final answer in explicit thinking mode.
    if enable_thinking is True and reasoning_budget is None:
        reasoning_budget = max_tokens // 2
    if reasoning_budget is not None:
        if enable_thinking is False:
            raise ValueError('reasoning_budget requires thinking on or auto.')
        if (isinstance(reasoning_budget, bool) or not isinstance(reasoning_budget, int)
                or not 0 <= reasoning_budget < max_tokens):
            raise ValueError('reasoning_budget must be an integer from 0 to max_tokens - 1.')
    exe, model = _cli_paths(llama_path, model_path)
    prompt, folder = Path(prompt_path).resolve(), Path(outputpath)
    folder.mkdir(parents=True, exist_ok=True)
    threads = default_threads() if threads is None else threads
    trained = gguf_context(model, deadline=deadline)
    env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_ARG_')}
    env['LLAMA_ARG_OFFLINE'] = '1'
    env['HF_HUB_OFFLINE'] = '1'
    env['HF_DATASETS_OFFLINE'] = '1'
    count, count_method = _cli_count(exe, model, prompt,
                                     _remaining(deadline, tokenization_timeout), env)
    if context is None:
        # Avoid allocating a huge advertised context; grow the default only
        # as needed, up to 32k, subject to the model's advertised capacity.
        # Integer arithmetic rounds the required budget up to a multiple of 4096.
        needed = ((count + max_tokens + RESERVE + 4095) // 4096) * 4096
        context = min(max(16384, needed), 32768, trained) if trained else 16384
    if trained and context > trained:
        raise ValueError(f'Context {context} exceeds GGUF advertised context {trained}.')
    _budget(count, context, max_tokens)
    print(f'CLI context={context}; prompt budget={count} ({count_method}); threads={threads}',
          flush=True)
    reasoning_mode = {True: 'on', False: 'off', None: 'auto'}[enable_thinking]
    cmd = [str(exe), '-m', str(model), '-f', str(prompt), '-t', str(threads), '-tb', str(threads),
           '-ngl', str(gpu_layers), '-c', str(context), '-n', str(max_tokens),
           '--reasoning', reasoning_mode, '--temp', str(temperature),
           '--single-turn', '--simple-io', '--no-context-shift', '--no-escape']
    if reasoning_budget is not None:
        cmd.extend(['--reasoning-budget', str(reasoning_budget)])
    # Keep the prompt echo as a framing marker, not as part of the saved answer.
    first, parts, footer, started, thinking, reason_chars = None, [], False, False, False, 0
    # The b11896 CLI may print the first prompt line after "> " and a
    # second, truncated line. Compare the echo against the original prompt,
    # so echoed instructions are never counted as generated answer text.
    prompt_lines = prompt.read_text(encoding='utf-8').splitlines()
    echo_index, echo_done = 0, False
    events: queue.Queue[str | None] = queue.Queue()
    print('Starting local llama-cli; model loading may take time...', flush=True)
    generation_timeout = _remaining(deadline, timeout)
    start = time.perf_counter()
    generation_deadline = start + generation_timeout
    with ((folder / 'llama_stdout.txt').open('w', encoding='utf-8') as raw,
          (folder / 'llama_stderr.txt').open('w', encoding='utf-8') as err,
          subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err,
                           text=True, encoding='utf-8', errors='replace', bufsize=1, env=env)
          as proc):

        def reader() -> None:
            """Keep the caller responsive to the generation deadline while reading stdout."""
            try:
                for line in proc.stdout:
                    events.put(line)
            finally:
                events.put(None)

        worker = threading.Thread(target=reader, daemon=True)
        try:
            worker.start()
            while True:
                remaining = generation_deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError('CLI generation timed out.')
                try:
                    line = events.get(timeout=min(remaining, .2))
                except queue.Empty:
                    continue
                if line is None:
                    break
                raw.write(line)
                raw.flush()
                text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', line)
                # Skip startup banners until a recognizable prompt echo marker appears.
                # This is specific to compatible llama.cpp CLI output formats.
                if not started:
                    marker = text.lstrip().rstrip('\r\n')
                    if prompt_lines and marker.startswith('> '):
                        started, echo_done = _prompt_echo(marker[2:], prompt_lines[0])
                        if started:
                            echo_index = 1
                    continue
                if not echo_done:
                    candidate = text.rstrip('\r\n')
                    # A line reduced to the truncation marker also ends the echo.
                    if candidate.strip() in ('(truncated)', '... (truncated)', '… (truncated)'):
                        echo_done = True
                        continue
                    if echo_index < len(prompt_lines):
                        matched, echo_done = _prompt_echo(candidate, prompt_lines[echo_index])
                        if matched:
                            echo_index += 1
                            continue
                    echo_done = True
                # The runtime footer marks the end of the answer in the expected format.
                if re.match(r'^\s*\[\s*Prompt:.*Generation:', text):
                    footer = True
                    continue
                if footer:
                    continue
                text, thinking, hidden = _answer_line(text, thinking)
                reason_chars += hidden
                if text.strip() and first is None:
                    first = time.perf_counter() - start
                parts.append(text)
                print(_review_headings(text), end='', flush=True)
            try:
                code = proc.wait(timeout=max(0, generation_deadline - time.perf_counter()))
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError('CLI generation timed out.') from exc
            if code:
                raise RuntimeError(f'llama-cli exited with code {code}; inspect llama_stderr.txt.')
        finally:
            # On timeout, interruption or failure, terminate the subprocess and wait
            # for cleanup so the model does not remain loaded unnecessarily.
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if worker.ident is not None:
                worker.join(timeout=1)
    answer = ''.join(parts).strip()
    metrics = {'backend': 'cli', 'context': context, 'context_model_metadata': trained,
               'prompt_budget_count': count, 'prompt_count_method': count_method,
               'total_request_seconds': round(time.perf_counter() - start, 2),
               'first_text_seconds': None if first is None else round(first, 2),
               'word_count': len(answer.split()), 'finish_reason': 'unknown_cli_exit_zero',
               'reasoning_characters_received': reason_chars, 'usage': {}, 'server_timings': {},
               'notes': ['CLI exit status does not establish EOS versus token limit. '
                         'Check completeness.',
                         'CLI live output is line-buffered and includes model-loading time.']}
    # A finished process is not necessarily a finished response. Never save
    # an unfinished reasoning block as an executive summary.
    metrics['enable_thinking'] = enable_thinking
    metrics['reasoning_budget'] = reasoning_budget
    metrics['max_tokens'] = max_tokens
    echo_or_banner = re.search(r'^\s*(SETTING:|EVIDENCE:|TABLES:|WORKFLOW:|FINAL CHECKLIST'
                               r'|available commands:|Loading model)', answer, re.MULTILINE)
    if not started or not footer or thinking or not answer or echo_or_banner:
        metrics['finish_reason'] = ('unfinished_reasoning' if thinking
                                    else 'unisolated_or_empty_answer')
        (folder / 'llm_runtime.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        raise IncompleteGeneration('No complete CLI answer; inspect raw logs and runtime metadata.')
    answer = _review_summary(answer)
    _save(folder, answer, metrics)
    return answer


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """HTTP handler that refuses redirects instead of forwarding evidence.

    Used with a proxy-free opener. This prevents an accidental redirect from a
    local endpoint to a different address. An explicitly configured remote
    endpoint still receives the prompt; it is not made safe by this handler.
    """
    def redirect_request(self, req: urllib.request.Request, fp: BinaryIO, code: int,
                         msg: str, headers: Message, newurl: str) -> None:
        """Keep evidence at the explicitly configured endpoint."""
        return None


def _server_base(server_url: str, allow_remote_server: bool) -> tuple[str, bool]:
    """Validate the configured destination before opening an HTTP connection."""
    if not isinstance(allow_remote_server, bool):
        raise ValueError('allow_remote_server must be True or False.')
    if (not isinstance(server_url, str) or not server_url.isascii()
            or not re.fullmatch(r'[!-~]+', server_url) or any(c in server_url for c in '\\?#')):
        raise ValueError('Provide an explicit HTTP(S) server URL without whitespace, '
                         'backslashes, query or fragment.')
    url = urlsplit(server_url)
    if (url.scheme not in ('http', 'https') or url.hostname is None
            or not re.fullmatch(r'(?:[a-zA-Z0-9.-]+|\[[a-fA-F0-9:.]+\])(?::[0-9]+)?',
                                url.netloc) or url.port == 0):
        raise ValueError('Provide an HTTP(S) server URL with a valid host and optional port, '
                         'without credentials.')
    if not re.fullmatch(r"(?:[a-zA-Z0-9/._~!$&'()*+,;=:@-]|%[a-fA-F0-9]{2})*", url.path):
        raise ValueError('Use a valid URL-encoded server path.')
    host = url.hostname
    try:
        address = ip_address(host)
    except ValueError:
        labels = host.removesuffix('.').split('.')
        if (len(host.removesuffix('.')) > 253
                or any(not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label)
                       for label in labels)
                or all(re.fullmatch(r'(?:[0-9]+|0x[a-f0-9]+)', label) for label in labels)):
            raise ValueError('Provide a DNS hostname or a standard IPv4 or IPv6 literal.') from None
        loopback = host == 'localhost'
    else:
        loopback = (address == IPv6Address('::1') if isinstance(address, IPv6Address)
                    else address.is_loopback)
    if not loopback:
        if not allow_remote_server:
            raise ValueError('Remote servers require allow_remote_server=True and an HTTPS URL. '
                             'The configured server receives the full prompt.')
        if url.scheme != 'https':
            raise ValueError('Remote servers require HTTPS with certificate verification.')
    return url.geturl().rstrip('/'), loopback


class _LocalhostHandler(urllib.request.HTTPSHandler, urllib.request.HTTPHandler):
    """Use loopback sockets for localhost while preserving the HTTP and TLS hostname."""

    def do_open(self, http_class: type[HTTPConnection], req: urllib.request.Request,
                **conn_args: Any) -> HTTPResponse:
        def local_socket(address: tuple[str, int], timeout: float,
                         source_address: tuple[str, int] | None = None) -> socket.socket:
            port = address[1]
            try:
                return socket.create_connection(('::1', port), timeout, source_address)
            except OSError:
                return socket.create_connection(('127.0.0.1', port), timeout, source_address)

        def connection(host: str, **kwargs: Any) -> HTTPConnection:
            client = http_class(host, **kwargs)
            # Pin only the socket destination. http.client keeps localhost for TLS verification.
            client._create_connection = local_socket  # pylint: disable=protected-access
            return client

        return super().do_open(connection, req, **conn_args)


def generate_server(llama_path: str | Path | None, model_path: str | Path | None,
                    prompt_path: str | Path, outputpath: str | Path, *, context: int | None = None,
                    max_tokens: int = 900, timeout: float = 3600, tokenization_timeout: float = 60,
                    total_timeout: float | None = None, server_url: str = DEFAULT_SERVER,
                    allow_remote_server: bool = False, enable_thinking: bool | None = False,
                    temperature: float = 0.0) -> str:
    """Communicate with a running llama-server through its HTTP endpoints.

    Parameters
    ----------
    llama_path, model_path : str, pathlib.Path or None
        CLI executable and local GGUF model paths, or environment-variable
        fallbacks. Ignored for server execution, since its model is already loaded.
    prompt_path : str or pathlib.Path
        UTF-8 prompt file produced by McfLlm.report().
    outputpath : str or pathlib.Path
        Output directory for the generated text and diagnostics.
    context : int or None, default None
        Context budget in tokens. If omitted, attempt automatic detection;
        the strategy is backend-specific. Explicit values must fit model or
        server metadata where it is available.
    max_tokens : int, default 900
        Maximum generated tokens, not words. Thinking tokens may use this budget.
    timeout : float, default 3600
        CLI generation subprocess deadline or server blocking HTTP timeout.
    tokenization_timeout : float, default 60
        Separate timeout for tokenization (and server context discovery).
    total_timeout : float or None, default None
        Elapsed deadline in seconds for context discovery, prompt tokenization
        and generation. Phase-specific timeouts also apply. A request already
        running on the server may continue after the caller returns.
    enable_thinking : bool or None, default False
        Request disabled/enabled reasoning, or None to use model default.
        Compatibility depends on the model, chat template and llama.cpp build.
    temperature : float, default 0.0
        Nonnegative generation temperature; zero is deterministic sampling
        intent, not a guarantee of bitwise reproducibility across hardware.
    server_url : str, default 'http://127.0.0.1:8080'
        Base URL of the running server. Loopback means the user's own machine.
        An explicit remote destination receives the full prompt.
    allow_remote_server : bool, default False
        Permit a remote destination only over HTTPS with certificate verification.
        The default permits literal loopback addresses and localhost.

    Returns
    -------
    str
        Assembled final-answer text. Saves executive_summary.txt and
        llm_runtime.json on successful completion.

    Raises
    ------
    ValueError
        Invalid server URL or unknown/insufficient context.
    TimeoutError
        Optional total generation deadline exceeded.
    RuntimeError
        Error reported by the server or incomplete/empty generation.

    Notes
    -----
    An optional GET /props attempts to retrieve the configured context per slot.
    Two POST requests are then made: /tokenize measures the raw prompt tokens
    for the context check; /v1/chat/completions requests actual generation.
    The server must be started separately with the desired model, threads, GPU
    configuration and context. Incoming server-sent events are decoded by a
    reader thread and placed in a queue. Text is displayed progressively and
    only final content is assembled; separate reasoning content is counted.
    The blocking HTTP timeout is not a total generation timeout. An optional
    caller deadline does not guarantee cancellation inside the server.
    """
    # Keep both backends callable with the same positional and keyword path arguments.
    del llama_path, model_path
    deadline = None if total_timeout is None else time.perf_counter() + total_timeout
    base, loopback = _server_base(server_url, allow_remote_server)
    url = urlsplit(base)
    if not loopback:
        print(f'Sending the full prompt to the remote HTTPS server at {url.netloc}.', flush=True)
    folder = Path(outputpath)
    folder.mkdir(parents=True, exist_ok=True)
    # Read the already constructed prompt. Neither evidence.json nor raw data
    # are read by this adapter.
    prompt = Path(prompt_path).read_text(encoding='utf-8')
    handlers = [urllib.request.ProxyHandler({}), _NoRedirect()]
    if url.hostname == 'localhost':
        handlers.append(_LocalhostHandler(context=ssl.create_default_context()))
    elif url.scheme == 'https':
        handlers.append(urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    opener = urllib.request.build_opener(*handlers)

    def request(endpoint: str, payload: dict[str, Any] | None = None,
                wait: float = 60) -> HTTPResponse:
        """Send a GET or JSON POST request to the configured server."""
        data = None if payload is None else json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(base + endpoint, data=data,
                                     headers={'Content-Type': 'application/json'})
        return opener.open(req, timeout=_remaining(deadline, wait))

    payload = {'messages': [{'role': 'user', 'content': prompt}], 'temperature': temperature,
               'max_tokens': max_tokens, 'stream': True, 'stream_options': {'include_usage': True},
               'cache_prompt': False}
    if enable_thinking is not None:
        payload['chat_template_kwargs'] = {'enable_thinking': enable_thinking}
    events: queue.Queue[dict[str, Any] | Exception | None] = queue.Queue()
    cancelled = threading.Event()
    detected, count = None, 0
    generation_start = time.perf_counter()

    def read_json(response: HTTPResponse) -> Any:
        """Check the elapsed deadline between reads from a slow preflight response."""
        if deadline is None:
            return json.load(response)
        document = bytearray()
        while True:
            _remaining(deadline, tokenization_timeout)
            data = response.read1(65536)
            if not data:
                return json.loads(document)
            document.extend(data)

    def reader() -> None:
        """Run preflight and generation under the same caller deadline."""
        nonlocal detected, count, context, generation_start
        try:
            try:
                with request('/props', wait=tokenization_timeout) as response:
                    detected = int(read_json(response)['default_generation_settings']['n_ctx'])
                    if detected <= 0:
                        detected = None
            except ssl.SSLError:
                raise
            except URLError as exc:
                if isinstance(exc.reason, ssl.SSLError):
                    raise
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Older servers can omit the optional /props context metadata.
            if cancelled.is_set():
                return
            _remaining(deadline, tokenization_timeout)
            if context is None:
                if detected is None:
                    raise ValueError('Server context could not be detected via /props. '
                                     'Specify context matching the running server.')
                context = detected
            elif detected is not None and context > detected:
                raise ValueError(f'Requested context {context} exceeds server slot context '
                                 f'{detected}.')
            with request('/tokenize', {'content': prompt}, tokenization_timeout) as response:
                tokens = read_json(response)['tokens']
                if not isinstance(tokens, list):
                    raise ValueError('Server /tokenize returned an invalid token list.')
                count = len(tokens)
            if cancelled.is_set():
                return
            _budget(count, context, max_tokens)
            print(f'Server context={context}; raw prompt tokens={count}', flush=True)
            generation_start = time.perf_counter()
            with request('/v1/chat/completions', payload, timeout) as response:
                for raw in response:
                    if cancelled.is_set():
                        break
                    line = raw.decode('utf-8').strip()
                    if line.startswith('data:'):
                        data = line[5:].strip()
                        if data == '[DONE]':
                            break
                        events.put(json.loads(data))
        # Forward every worker error to the caller before sending the end-of-stream sentinel.
        except Exception as exc:  # pylint: disable=broad-exception-caught
            events.put(exc)
        finally:
            events.put(None)

    threading.Thread(target=reader, daemon=True).start()
    pending = []
    parts, first, usage, timings, finish, reason_chars = [], None, {}, {}, None, 0
    thinking = False

    def emit(line: str) -> None:
        """Filter complete lines so reasoning tags and headings can span server events."""
        nonlocal thinking, reason_chars
        clean, thinking, hidden = _answer_line(line, thinking)
        reason_chars += hidden
        if clean:
            parts.append(clean)
            print(_review_headings(clean), end='', flush=True)

    print('Starting LLM request; waiting for first text...', flush=True)
    try:
        while True:
            try:
                wait = _remaining(deadline, 0.2)
                event = events.get(timeout=wait)
            except queue.Empty:
                continue
            if event is None:
                break
            if isinstance(event, Exception):
                raise event
            if event.get('error'):
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            timings = event.get('timings') or timings
            for choice in event.get('choices', []):
                finish = choice.get('finish_reason') or finish
                delta = choice.get('delta') or {}
                reason_chars += len(delta.get('reasoning_content') or '')
                content = delta.get('content') or ''
                if content:
                    if first is None:
                        first = time.perf_counter() - generation_start
                        print(f'First text after {first:.2f} seconds\n', flush=True)
                    for chunk in content.splitlines(keepends=True):
                        pending.append(chunk)
                        if chunk.endswith(('\r', '\n')):
                            emit(''.join(pending))
                            pending.clear()
        if pending:
            emit(''.join(pending))
    finally:
        # Signal the reader to stop when it next regains control; close occurs
        # when its response context manager exits.
        cancelled.set()
    answer = ''.join(parts).strip()
    metrics = {'backend': 'server', 'context': context, 'detected_context': detected,
               'prompt_budget_count': count, 'prompt_count_method': 'server tokenizer (raw prompt)',
               'total_request_seconds': round(time.perf_counter() - generation_start, 2),
               'first_text_seconds': None if first is None else round(first, 2),
               'word_count': len(answer.split()), 'finish_reason': finish,
               'reasoning_characters_received': reason_chars, 'usage': usage,
               'server_timings': timings}
    metrics['enable_thinking'] = enable_thinking
    metrics['max_tokens'] = max_tokens
    if thinking:
        finish = 'unfinished_reasoning'
        metrics['finish_reason'] = finish
    if finish != 'stop' or not answer:
        (folder / 'incomplete_response.txt').write_text(answer, encoding='utf-8')
        (folder / 'llm_runtime.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
        raise IncompleteGeneration(f'Incomplete or empty server response: '
                                   f'finish_reason={finish!r}.')
    answer = _review_summary(answer)
    _save(folder, answer, metrics)
    return answer


def generate(llama_path: str | Path | None, model_path: str | Path | None,
             prompt_path: str | Path, outputpath: str | Path, *, threads: int | None = None,
             context: int | None = None, max_tokens: int = 900, timeout: float = 3600,
             backend: str = 'server', server_url: str = DEFAULT_SERVER,
             allow_remote_server: bool = False,
             tokenization_timeout: float = 60, total_timeout: float | None = None,
             gpu_layers: int = 0, enable_thinking: bool | None = False, temperature: float = 0.0,
             reasoning_budget: int | None = None) -> str:
    """Validate backend settings and dispatch to the selected local adapter.

    Parameters
    ----------
    llama_path, model_path : str, pathlib.Path or None
        CLI executable and local GGUF model paths, or environment-variable
        fallbacks. Ignored for server execution, since its model is already loaded.
    prompt_path : str or pathlib.Path
        UTF-8 prompt file produced by McfLlm.report().
    outputpath : str or pathlib.Path
        Output directory for the generated text and diagnostics.
    threads : int or None, default None
        CLI thread count, automatically selected if omitted. Ignored by server.
    context : int or None, default None
        Context budget in tokens. If omitted, attempt automatic detection;
        the strategy is backend-specific. Explicit values must fit model or
        server metadata where it is available.
    max_tokens : int, default 900
        Maximum generated tokens, not words. Thinking tokens may use this budget.
    timeout : float, default 3600
        CLI generation subprocess deadline or server blocking HTTP timeout.
    tokenization_timeout : float, default 60
        Separate timeout for tokenization (and server context discovery).
    total_timeout : float or None, default None
        Elapsed deadline in seconds for context discovery, prompt tokenization
        and generation. Phase-specific timeouts also apply. A request already
        running on the server may continue after the caller returns.
    enable_thinking : bool or None, default False
        Request disabled/enabled reasoning, or None to use model default.
        Compatibility depends on the model, chat template and llama.cpp build.
    temperature : float, default 0.0
        Nonnegative generation temperature; zero is deterministic sampling
        intent, not a guarantee of bitwise reproducibility across hardware.
    backend : {'server', 'cli'}, default 'server'
        Select already-running HTTP server or locally launched CLI subprocess.
    server_url : str, default 'http://127.0.0.1:8080'
        Configurable server base address. The CLI ignores it.
    allow_remote_server : bool, default False
        Opt in to sending the full prompt to a remote HTTPS server. Localhost
        and literal loopback addresses work by default. The CLI ignores this option.
    gpu_layers : int, default 0
        CLI GPU-offload layer count. Server GPU settings are external.
    reasoning_budget : int or None, default None
        CLI reasoning-token limit below max_tokens. With enable_thinking=True,
        the default is half of max_tokens, rounded down.

    Returns
    -------
    str
        Generated text from the selected adapter.

    Raises
    ------
    ValueError
        Invalid backend or option value. Adapter errors are propagated to caller.
    """
    if backend not in ('cli', 'server'):
        raise ValueError('backend must be cli or server.')
    for name, value in [('threads', threads), ('context', context), ('max_tokens', max_tokens)]:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)
                                  or value <= 0):
            raise ValueError(f'{name} must be a positive integer or None where allowed.')
    if max_tokens is None:
        raise ValueError('max_tokens must be a positive integer.')
    for name, value in [('timeout', timeout), ('tokenization_timeout', tokenization_timeout),
                        ('total_timeout', total_timeout)]:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not 0 < value < float('inf')):
            raise ValueError(f'{name} must be positive and finite.')
    if timeout is None or tokenization_timeout is None:
        raise ValueError('timeout and tokenization_timeout must be specified.')
    if isinstance(gpu_layers, bool) or not isinstance(gpu_layers, int) or gpu_layers < 0:
        raise ValueError('gpu_layers must be a nonnegative integer.')
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise ValueError('enable_thinking must be True, False or None.')
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not 0 <= temperature < float('inf')):
        raise ValueError('temperature must be nonnegative and finite.')
    common = {'context': context, 'max_tokens': max_tokens, 'timeout': timeout,
              'tokenization_timeout': tokenization_timeout, 'total_timeout': total_timeout,
              'enable_thinking': enable_thinking, 'temperature': temperature}
    if backend == 'cli':
        return generate_cli(llama_path, model_path, prompt_path, outputpath, threads=threads,
                            gpu_layers=gpu_layers, reasoning_budget=reasoning_budget, **common)
    if reasoning_budget is not None:
        raise ValueError('reasoning_budget is supported by the CLI backend only.')
    return generate_server(llama_path, model_path, prompt_path, outputpath,
                           server_url=server_url, allow_remote_server=allow_remote_server,
                           **common)
