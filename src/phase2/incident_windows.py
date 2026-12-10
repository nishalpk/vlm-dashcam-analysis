"""Frame and timestamp metadata for incident clip windows."""

DEFAULT_CONTEXT_SECONDS = 5.0


class IncidentWindow:
    def __init__(
        self,
        trigger_frame: int,
        fps: float,
        before_s: float = DEFAULT_CONTEXT_SECONDS,
        after_s: float = DEFAULT_CONTEXT_SECONDS,
        total_frames: int | None = None,
    ):
        if fps <= 0:
            raise ValueError("fps must be greater than zero")
        self.trigger_frame = trigger_frame
        self.trigger_frames = [trigger_frame]
        self.fps = fps
        before_frames = int(fps * before_s)
        after_frames = int(fps * after_s)
        self.start_frame = max(0, trigger_frame - before_frames)
        self.end_frame = trigger_frame + after_frames
        if total_frames is not None:
            self.end_frame = min(total_frames, self.end_frame)
        self.start_sec = self.start_frame / fps
        self.end_sec = self.end_frame / fps
        self._refresh_metadata()

    def _refresh_metadata(self) -> None:
        self.duration_sec = max(0.0, self.end_sec - self.start_sec)
        self.metadata = {
            "start_sec": round(self.start_sec, 2),
            "end_sec": round(self.end_sec, 2),
            "duration_sec": round(self.duration_sec, 2),
        }

    def merge_with(self, other: "IncidentWindow") -> None:
        """Extend this window to include another nearby trigger window."""
        if self.fps != other.fps:
            raise ValueError("Cannot merge incident windows with different FPS values")
        self.start_frame = min(self.start_frame, other.start_frame)
        self.end_frame = max(self.end_frame, other.end_frame)
        self.trigger_frames.extend(other.trigger_frames)
        self.start_sec = self.start_frame / self.fps
        self.end_sec = self.end_frame / self.fps
        self._refresh_metadata()

    def __repr__(self) -> str:
        return (
            f"IncidentWindow(trigger={self.trigger_frame}, "
            f"range=[{self.start_frame}-{self.end_frame}], "
            f"time=[{self.start_sec:.2f}s-{self.end_sec:.2f}s], "
            f"duration={self.duration_sec:.2f}s)"
        )


def merge_incident_windows(
    windows: list[IncidentWindow],
    merge_gap_s: float = 3.0,
    minimum_duration_s: float = 1.0,
) -> list[IncidentWindow]:
    """Merge close/overlapping windows and discard fragments under one second."""
    merged: list[IncidentWindow] = []
    for window in sorted(windows, key=lambda item: (item.start_frame, item.end_frame)):
        if merged:
            previous = merged[-1]
            gap_s = window.start_sec - previous.end_sec
            if gap_s < merge_gap_s:
                previous.merge_with(window)
                continue
        merged.append(window)

    return [window for window in merged if window.duration_sec >= minimum_duration_s]
