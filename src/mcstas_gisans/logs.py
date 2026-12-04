"""
Logging of mcstas_gisans (review F-08). Every module logs to logging.getLogger(__name__) (children of the package
logger 'mcstas_gisans'); the command line tools call setup_logging once, worker processes with a label.

Output format: INFO lines are the message as it is (the lines that scripts parse, e.g. "Fit Eval #", are unchanged);
WARNING and ERROR lines start with "WARNING: " / "ERROR: " (unless the message already does); DEBUG lines (shown with
-v/--verbose) start with "DEBUG: ". Lines of worker processes (simulation pools, mg_cluster_worker) start with
"[host:pid] ", so that the output of many processes on many nodes can be told apart. Everything goes to the standard
output of the moment (sys.stdout at the time of the message), like print did.
"""
import logging
import os
import socket
import sys
from typing import Optional

PACKAGE = 'mcstas_gisans'


class _StdoutHandler(logging.Handler):
    """Writes to the current sys.stdout (also when it is replaced after the setup, e.g. by pytest or a redirect)."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stdout.write(self.format(record) + '\n')
            sys.stdout.flush()
        except Exception:
            self.handleError(record)


class _Formatter(logging.Formatter):
    def __init__(self, label: Optional[str] = None):
        super().__init__()
        self.label = label

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        if record.exc_info:
            message += '\n' + self.formatException(record.exc_info)
        if record.levelno != logging.INFO:
            level = record.levelname
            stripped = message.lstrip('\n')
            if not stripped.lstrip().upper().startswith(level):
                message = message[:len(message) - len(stripped)] + f"{level}: {stripped}"
        if self.label:
            message = '\n'.join(f"[{self.label}] {line}" if line else line for line in message.split('\n'))
        return message


def process_label() -> str:
    """host:pid of this process (the label of worker processes)."""
    return f"{socket.gethostname().split('.')[0]}:{os.getpid()}"


def setup_logging(verbose: bool = False, label: Optional[str] = None) -> None:
    """Configure the package logger: INFO (DEBUG with verbose) to the standard output, lines prefixed with label."""
    logger = logging.getLogger(PACKAGE)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = _StdoutHandler()
    handler.setFormatter(_Formatter(label))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.propagate = False


def setup_worker_logging(verbose: bool = False) -> None:
    """setup_logging in a worker process, with its host:pid label."""
    setup_logging(verbose, label=process_label())
