"""A configured log file and the console both receive the log.

Every install's server-config carries ``log_file``, and the console must keep
the log as well: ``docker logs`` and the desktop app's server log read stdout.
"""

import io
import logging
import sys
import threading

import pytest
import uvicorn

from pixlstash import app
from pixlstash.pixl_logging import uvicorn_log_config


async def _no_app(scope, receive, send):
    """Stand-in ASGI app: building a uvicorn.Config never calls it."""


@pytest.fixture
def root_logging():
    """Restore the root logger, the loggers uvicorn's config replaces, and the
    process-wide thread hook ``setup_logging`` installs."""
    saved_thread_hook = threading.excepthook
    saved = [
        (logger, list(logger.handlers), logger.level, logger.propagate)
        for logger in [logging.getLogger()]
        + [logging.getLogger(name) for name in uvicorn_log_config["loggers"]]
    ]
    root = logging.getLogger()
    try:
        yield root
    finally:
        for logger, handlers, level, propagate in saved:
            for handler in logger.handlers:
                if handler not in handlers:
                    handler.close()
            logger.handlers = handlers
            logger.setLevel(level)
            logger.propagate = propagate
        threading.excepthook = saved_thread_hook


@pytest.mark.parametrize("level", ["info", "debug"])
def test_the_log_file_and_the_console_both_get_the_log(
    tmp_path, root_logging, capsys, level
):
    log_file = tmp_path / "logs" / "server.log"
    app._configure_logging({"log_level": level, "log_file": str(log_file)})
    logging.getLogger("pixlstash.example").warning("example-line-%s", level)
    for handler in root_logging.handlers:
        handler.flush()

    assert f"example-line-{level}" in log_file.read_text(encoding="utf-8")
    console = capsys.readouterr()
    assert f"example-line-{level}" in console.out + console.err, (
        "the console lost the log"
    )


@pytest.mark.parametrize("level", ["info", "debug"])
def test_the_log_file_and_level_hold_once_the_server_starts(
    tmp_path, root_logging, capsys, level
):
    """Building a listener applies ``uvicorn_log_config``, as ``Server.run``
    does, and the log file and the configured level must outlast it."""
    log_file = tmp_path / "server.log"
    app._configure_logging({"log_level": level, "log_file": str(log_file)})
    uvicorn.Config(_no_app, log_config=uvicorn_log_config)
    logging.getLogger("pixlstash.example").log(
        getattr(logging, level.upper()), "after-start-%s", level
    )

    assert f"after-start-{level}" in log_file.read_text(encoding="utf-8")
    console = capsys.readouterr()
    assert f"after-start-{level}" in console.out + console.err, (
        "the console lost the log"
    )


def test_the_log_file_rolls_over_and_keeps_a_bounded_number(
    tmp_path, root_logging, monkeypatch
):
    monkeypatch.setattr("pixlstash.pixl_logging.LOG_FILE_MAX_BYTES", 1024)
    monkeypatch.setattr("pixlstash.pixl_logging.LOG_FILE_BACKUP_COUNT", 2)
    log_file = tmp_path / "server.log"
    app._configure_logging({"log_level": "info", "log_file": str(log_file)})
    for n in range(100):
        logging.getLogger("pixlstash.example").info("rotation-line-%03d", n)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "server.log",
        "server.log.1",
        "server.log.2",
    ]
    assert "rotation-line-099" in log_file.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "where, level",
    [("a-directory", "info"), ("under-a-file", "info"), ("a-directory", "error")],
)
def test_a_log_file_that_cannot_open_leaves_the_console_and_a_warning(
    tmp_path, root_logging, capsys, where, level
):
    """A log path naming a directory, or one whose folder cannot be made, must
    not stop start-up: the console keeps the log and says why the file did not."""
    if where == "a-directory":
        log_file = tmp_path / "server.log"
        log_file.mkdir()
    else:
        (tmp_path / "not-a-folder").write_text("")
        log_file = tmp_path / "not-a-folder" / "server.log"

    app._configure_logging({"log_level": level, "log_file": str(log_file)})
    logging.getLogger("pixlstash.example").error("console-only-line")

    console = capsys.readouterr()
    assert "console-only-line" in console.out + console.err
    assert f"Could not open the log file {log_file}" in console.out + console.err
    assert not any(
        isinstance(handler, logging.FileHandler) for handler in root_logging.handlers
    )


def test_an_exception_escaping_a_thread_reaches_the_log_file(tmp_path, root_logging):
    """A worker thread can die during boot, before ``Server.run``, so the hook
    that logs it is installed with the log file itself."""
    log_file = tmp_path / "server.log"
    app._configure_logging({"log_level": "info", "log_file": str(log_file)})

    def crash():
        raise RuntimeError("test-thread-failure")

    worker = threading.Thread(target=crash, name="test-crashing-worker")
    worker.start()
    worker.join()
    for handler in root_logging.handlers:
        handler.flush()

    logged = log_file.read_text(encoding="utf-8")
    assert "Unhandled exception in thread test-crashing-worker" in logged
    assert "RuntimeError: test-thread-failure" in logged


def test_uvicorns_errors_reach_the_log_file_and_its_access_log_does_not(
    tmp_path, root_logging, capsys
):
    """An "Exception in ASGI application" traceback is logged on uvicorn.error
    and must reach the log file, still redacted; the access log stays on the
    console, as a line per request would fill the size-bounded file."""
    log_file = tmp_path / "server.log"
    app._configure_logging({"log_level": "info", "log_file": str(log_file)})
    uvicorn.Config(_no_app, log_config=uvicorn_log_config)
    uvicorn_error = logging.getLogger("uvicorn.error")
    uvicorn_error.error("Exception in ASGI application")
    uvicorn_error.info(
        '%s - "WebSocket %s" [accepted]', "client", "/ws?token=test-secret-token"
    )
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "client", "GET", "/api/v1/pictures", "1.1", 200
    )
    for handler in root_logging.handlers:
        handler.flush()

    written = log_file.read_text(encoding="utf-8")
    assert "Exception in ASGI application" in written
    assert "token=<redacted>" in written
    assert "test-secret-token" not in written
    assert "/api/v1/pictures" not in written
    console = capsys.readouterr()
    shown = console.out + console.err
    assert shown.count("Exception in ASGI application") == 1
    assert "/api/v1/pictures" in shown


def test_a_token_in_a_logged_traceback_is_redacted(tmp_path, root_logging, capsys):
    """The traceback under "Exception in ASGI application" goes through the
    same token redaction as the message, in the file and on the console; the
    rest of the traceback is kept."""
    log_file = tmp_path / "server.log"
    app._configure_logging({"log_level": "info", "log_file": str(log_file)})
    uvicorn.Config(_no_app, log_config=uvicorn_log_config)
    try:
        raise RuntimeError("GET /x?share_token=ok&token=test-secret-token failed")
    except RuntimeError:
        logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
    for handler in root_logging.handlers:
        handler.flush()

    console = capsys.readouterr()
    for text in (log_file.read_text(encoding="utf-8"), console.out + console.err):
        assert "test-secret-token" not in text
        assert "Traceback (most recent call last):" in text
        assert "RuntimeError: GET /x?share_token=ok&token=<redacted> failed" in text


def _run_main(monkeypatch, tmp_path, vault, listening):
    """Run ``app.main`` with ``vault`` behind a server whose ``run`` sets
    ``listening`` where the real one opens the port."""

    class _Server(app.Server):
        def __init__(self, **_kwargs):
            self.vault = vault

        def run(self):
            listening.set()

    monkeypatch.setattr(app, "Server", _Server)
    monkeypatch.setattr(app, "setup_logging", lambda **_kwargs: None)
    monkeypatch.setattr(app, "_prepare_startup_permissions", lambda *_args: None)
    config_path = str(tmp_path / "config" / "server-config.json")
    monkeypatch.setattr(sys, "argv", ["pixlstash", "--server-config", config_path])
    monkeypatch.setattr(app.sys, "stdin", io.StringIO())
    return app.main()


def test_the_port_opens_while_the_inference_engine_builds(monkeypatch, tmp_path):
    """A first start downloads the taggers while it builds the engine, which
    takes minutes on a slow link; the server listens meanwhile."""
    listening = threading.Event()
    built = threading.Event()
    seen = []

    class _Vault:
        def ensure_ready(self):
            seen.append(listening.wait(timeout=5))
            built.set()

    assert _run_main(monkeypatch, tmp_path, _Vault(), listening) == 0
    assert built.wait(timeout=5), "the engine was never built"
    assert seen == [True], "the port waited for the engine"


def test_a_failed_engine_build_is_logged_and_the_server_keeps_serving(
    monkeypatch, tmp_path, caplog
):
    listening = threading.Event()

    class _Vault:
        def ensure_ready(self):
            raise RuntimeError("test-model-download-failed")

    assert _run_main(monkeypatch, tmp_path, _Vault(), listening) == 0
    for thread in threading.enumerate():
        if thread.name == "inference-engine-build":
            thread.join(timeout=5)
    failures = [
        record
        for record in caplog.records
        if record.getMessage().startswith("Could not build the inference engine")
    ]
    assert len(failures) == 1, caplog.text
    assert "test-model-download-failed" in caplog.text
