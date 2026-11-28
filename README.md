# THE ROOM

**THE ROOM** is a real-time webcam experiment that combines MediaPipe pose and hand tracking, monocular depth estimation, and a software-rendered 3D object into an interactive augmented-reality scene.

The application detects the user's shoulders and hands, creates a calibrated six-sided Gesture Box around the upper body, and composites a rotating cube into the camera view using depth-aware occlusion.

## Features

- Live webcam capture with OpenCV
- Human pose, left-hand, and right-hand landmark detection using MediaPipe Holistic
- Relative depth estimation with Depth Anything V2
- Automatic Gesture Box calibration from shoulder landmarks
- Six-sided hand interaction boundaries with enter/exit hysteresis
- Rotating software-rendered cube
- Depth-aware object/person compositing
- On-screen calibration, status, and boundary-distance information
- Real-time timing measurements for pipeline stages

## Project Structure

```text
the-room/
├── main.py                 # Main application pipeline
├── box/                    # Gesture Box calibration and boundary checks
├── capture/                # Webcam capture wrapper
├── compositor/             # Depth-aware occlusion compositing
├── intent_bridge/          # Temporary hand-intent interface and controls
├── perception/             # MediaPipe pose and Depth Anything V2 models
├── render/                 # Cube and interaction-box renderers
├── requirements.txt        # Python dependencies
└── README.md
```

## Requirements

- Python 3.10 or newer
- A webcam
- Linux, Windows, or macOS
- Internet access for the first Depth Anything V2 model download
- A CUDA-enabled NVIDIA GPU is optional; the depth model runs on CPU when CUDA is unavailable

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/UtsavChandegara/THE-ROOM.git
cd THE-ROOM
```

Create and activate a virtual environment:

**Linux/macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

The application opens four windows:

| Window | Purpose |
|---|---|
| `Webcam` | Annotated webcam frame, interaction status, and boundary distances |
| `Depth` | Relative depth visualization |
| `Object` | Rendered rotating cube and its mask |
| `Composite` | Depth-composited final result |

## Controls

| Key | Action |
|---|---|
| Hold `Space` | Activate the temporary gesture state while a hand is inside the Gesture Box |
| `R` | Recalibrate the Gesture Box at the user's current position |
| `Q` | Quit the application |

The Gesture Box is also recalculated automatically until the first successful calibration. It remains fixed afterward so that recalibration is stable and intentional.

## How It Works

1. OpenCV captures a webcam frame.
2. MediaPipe Holistic detects body pose and hand landmarks.
3. Depth Anything V2 estimates a relative per-pixel depth map.
4. Shoulder depth and position calibrate the fixed six-sided interaction boundary.
5. The hand is tested against the normalized 2D boundaries and relative depth range.
6. A software renderer creates the cube and Gesture Box.
7. The compositor uses depth values to keep nearer camera elements visible above the cube.

Depth values are relative, not metric. They are used to compare surfaces within the same estimated frame and may require tuning for different cameras and environments.

## Known Limitations

- Depth Anything V2 inference is heavier than MediaPipe pose detection, so lower-end hardware may run at fewer frames per second.
- Relative depth and the boundary offsets are placeholders and may need tuning for a particular camera or room.
- Occlusion is based on estimated depth rather than a geometric 3D scene.
- The current intent bridge is a keyboard-based prototype. `IntentBridge.get_intent()` is designed to be replaced with a trained hand-intent model.
- The rendered cube and Gesture Box are software-rendered; PyOpenGL is currently a dependency for future hardware-accelerated rendering.

## Troubleshooting

- **Webcam cannot be opened:** Confirm that another application is not using the camera and that device `0` is the correct camera.
- **Model download fails:** Verify internet access and retry after the initial Hugging Face download completes.
- **Low frame rate:** Install a compatible CUDA PyTorch build and ensure a supported NVIDIA GPU is selected.
- **Gesture Box is incorrect:** Move back or adjust your position and press `R` to recalibrate.

## License

No license has been specified yet. Add a license file before reuse or redistribution of this project.
