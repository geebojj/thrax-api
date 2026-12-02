"""Uvicorn entrypoint shim preserving `uvicorn main:app`."""

from app.main import app  # noqa: F401
