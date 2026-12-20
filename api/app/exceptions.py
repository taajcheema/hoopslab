"""Custom exceptions for HoopsLab API."""

from __future__ import annotations


class APIError(Exception):
    """Base exception for structured API error responses."""

    def __init__(self, code: str, message: str, status_code: int = 400):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class ValidationError(APIError):
    """Input validation failed."""

    def __init__(self, message: str):
        super().__init__("validation_error", message, 400)


class NotFoundError(APIError):
    """Requested resource was not found."""

    def __init__(self, resource: str, identifier: str):
        super().__init__("not_found", f"{resource} not found: {identifier}", 404)


class TeamNotFoundError(NotFoundError):
    """NBA team identifier was not found."""

    def __init__(self, team_id: str):
        super().__init__("Team", team_id)


class GameNotFoundError(NotFoundError):
    """Live game event ID was not found."""

    def __init__(self, event_id: str):
        super().__init__("Game", event_id)
