"""Webcam and video demonstration. For usage, pass --help.

Requires a separately obtained SST-ReID checkpoint; see
`docs/WEBCAM_VIDEO_DEMO.md`. This script does not identify people by name.
"""
from sstreid_research.video_demo import main

if __name__ == "__main__":
    raise SystemExit(main())
