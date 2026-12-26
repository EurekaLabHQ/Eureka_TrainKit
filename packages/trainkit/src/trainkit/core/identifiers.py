"""Unified experiment identifiers used by the core engine and storage."""

import uuid


class ExperimentId(str):
    """Canonical UUID string for an experiment.

    ``ExperimentId`` is a ``str`` subclass so existing SQLite and filesystem
    APIs remain compatible, while new core APIs get validation and generation
    in one place.
    """

    def __new__(cls, value: str | uuid.UUID | None = None) -> "ExperimentId":
        if value is None:
            value = uuid.uuid4()
        try:
            normalized = str(uuid.UUID(str(value)))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Invalid experiment UUID: {value!r}") from exc
        return super().__new__(cls, normalized)

    @classmethod
    def generate(cls) -> "ExperimentId":
        """Generate a new random UUID identifier."""
        return cls()

    @classmethod
    def new(cls) -> "ExperimentId":
        """Alias for :meth:`generate`."""
        return cls.generate()

    @property
    def uuid(self) -> uuid.UUID:
        """Return the underlying :class:`uuid.UUID`."""
        return uuid.UUID(self)


def new_experiment_id() -> ExperimentId:
    """Generate a unified experiment identifier."""
    return ExperimentId.generate()
