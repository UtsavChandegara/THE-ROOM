# the-room

Minimal OpenCV webcam capture foundation.

## Run

Install dependencies with `pip install -r requirements.txt`, then run `python main.py`.
Press `q` in an OpenCV window to exit. While a hand is in the box, hold the
spacebar to trigger the temporary `active_gesture` state and freeze the cube.

## Known limitation

Depth Anything V2 inference is computationally heavier than the MediaPipe pose
detector. A lower frame rate is expected until the pipeline is optimized.
# the-room
