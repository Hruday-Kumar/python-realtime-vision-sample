# Python sample: real-time webcam processing

Selected code from a larger private project, a December 2025 prototype that
estimates how open a reader's eyes are and adjusts the display to match. The web
server, accounts and user interface are left out.

| File | What to look at |
|------|-----------------|
| `realtime_tracker.py` | `EyeTracker`: camera start, retry and shutdown, a background processing thread, state shared under a lock, per-user calibration, and two-stage smoothing (moving average, then exponential). `SessionTracker`: session and daily statistics. |
| `profile_config.py` | Loads saved calibration profiles, repairs invalid values, and upgrades the older single-profile format. |

## Setup

Windows (the camera code uses DirectShow), Python 3.9 to 3.12 and a webcam.

```bash
pip install -r requirements.txt
```

```python
import time
from realtime_tracker import EyeTracker

tracker = EyeTracker()
if tracker.start():
    time.sleep(10)
    print(tracker.get_state())
    tracker.stop()
```

If `screen-brightness-control` is installed, running this changes your screen
brightness.

## Known limits

- Eye openness is measured in pixels, so it changes with distance from the camera.
- The sample has no automated tests.
