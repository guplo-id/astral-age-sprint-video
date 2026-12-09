"""Entrypoint for make.fun's Astral Age Sprint.

The video is made before entering, by generate_video.py on the
entrant's own machine. This program only hands in the sheet of stills
(keyframes.jpg) that the video was made from: it copies it to
/output/entry.png and prints that path. Standard library only.
"""

import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(os.path.join(here, "keyframes.jpg"), out)
    print(out)


if __name__ == "__main__":
    main()
