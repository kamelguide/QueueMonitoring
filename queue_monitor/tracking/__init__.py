from queue_monitor.tracking.history import TrackHistory
from queue_monitor.tracking.track import Track

__all__ = ["Track", "TrackHistory", "PersonTracker"]


def __getattr__(name):
    # Import paresseux : PersonTracker dépend de PyTorch / Ultralytics.
    if name == "PersonTracker":
        from queue_monitor.tracking.tracker import PersonTracker
        return PersonTracker
    raise AttributeError(name)
