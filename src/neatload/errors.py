"""Exceptions that carry the CLI exit code they map to (see CLAUDE.md)."""


class NeatloadError(Exception):
    """Base class. The CLI exits with exit_code and prints the message."""

    exit_code: int = 1


class AmbiguityError(NeatloadError):
    """The data needs a human decision (a flag) before it can load. Exit 2."""

    exit_code = 2


class UnreadableInputError(NeatloadError):
    """The input file can't be read or decoded. Exit 3."""

    exit_code = 3


class ConfigError(NeatloadError):
    """Bad options or a conflict that needs a human (e.g. outputs exist). Exit 2."""

    exit_code = 2
