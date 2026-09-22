"""Errors a person can fix without reading a traceback."""


class TranscriberError(Exception):
    """A missing tool, an unknown model, or another expected setup problem."""
