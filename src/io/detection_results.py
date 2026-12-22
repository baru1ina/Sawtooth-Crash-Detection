import csv
import re
from itertools import count
from pathlib import Path


def shot_number(filename):
    match = re.fullmatch(r"(?:sht)?([0-9]+)", Path(filename).stem, re.IGNORECASE)
    return match.group(1) if match else ""


class ShotReport:
    def __init__(self, root, filename, channel, method):
        shot_dir = root / Path(filename).stem
        for attempt in count(1):
            self.directory = shot_dir if attempt == 1 else shot_dir / f"analysis_{attempt}"
            try:
                self.directory.mkdir()
                break
            except FileExistsError:
                if not self.directory.is_dir():
                    raise
        self.stats = dict(shot_number=shot_number(filename), requested_channel=channel, method=method)

    def write(self, events, status, error=None):
        summary = dict(self.stats, status=status,
                       crash_count=None if events is None else len(events))
        if error:
            summary["error"] = error
        times = [] if events is None else [float(t) for t in events]

        with (self.directory / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(summary)
        with (self.directory / "events.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["event", "time_s"])
            writer.writerows(enumerate(times, 1))
        with (self.directory / "results.txt").open("w", encoding="utf-8") as stream:
            for key, value in summary.items():
                if value is not None:
                    display = f"{value:.10g}" if isinstance(value, float) else value
                    print(f"{key} = {display}", file=stream)
            print("\nВремена срывов (с)", file=stream)
            for time in times:
                print(f"{time:.12g}", file=stream)
