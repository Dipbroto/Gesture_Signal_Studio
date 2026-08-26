# Gesture Signal Studio 🖐️📊

**A real-time hand-gesture-controlled signal processing lab built with Python.**

Your hands become a DSP control surface — fingers generate waveforms, pinch gestures control filter parameters, hand position controls sampling rates, and gestures trigger convolution, Fourier transforms, and more.

> Built for the **Linear Signal & Systems Lab** course (2-2).

---

## Features — 9 Interactive Modes

| Key | Mode | What It Demonstrates |
|-----|------|---------------------|
| `1` | 🎵 **Signal Generator** | Waveform generation, amplitude/frequency/phase control, signal addition & multiplication |
| `2` | 🔄 **Convolution** | Flip-and-slide convolution animation, impulse response, LTI systems |
| `3` | 📊 **Fourier Lab** | Fourier Series reconstruction, DFT vs FFT speed, magnitude/phase spectrum, windowing |
| `4` | 🎚️ **Sampling** | Nyquist theorem, aliasing detection, sinc reconstruction, quantization |
| `5` | 🔧 **Filter Design** | Butterworth/Chebyshev/Elliptic filters, Bode plots, pole-zero plots |
| `6` | 📐 **Transform Explorer** | Laplace & Z-transform, pole-zero placement, stability analysis, ROC |
| `7` | 🎮 **Signal Match Game** | Match a random target signal using gestures (waveform, frequency, amplitude, phase) |
| `8` | 🏝 **Image Filter Lab** | Capture snapshots and apply 2D spatial convolution filters using hand gestures |
| `9` | 🎥 **Video Filter Lab** | Interactively draw bounding boxes and apply real-time spatial filters on the live feed |

---

## Hand Gesture Controls

| Gesture | Action |
|---------|--------|
| **Hand position (Y)** | Control frequency, sampling rate, or filter order |
| **Hand position (X)** | Control cutoff frequency or bandwidth |
| **Pinch distance** | Control amplitude, zoom, or quantization bits |
| **Finger count** | Switch waveform type, filter type, or harmonic count |
| **Fist closed** | Toggle operation (add↔multiply) or clear state |
| **Wrist angle** | Control phase shift |
| **Both hands** | Left = primary signal/control, Right = secondary |

---

## Signal Processing Concepts Used

- **Signal Generation**: Sine, square, triangle, sawtooth waveforms
- **Signal Properties**: Amplitude scaling, time shifting, phase shifting, addition, multiplication
- **Convolution**: Discrete convolution, flip-and-slide visualization
- **Fourier Series**: Harmonic synthesis, Gibbs phenomenon
- **DFT / FFT**: Spectrum analysis, spectral leakage, windowing (Hamming, Hanning, Blackman)
- **Sampling Theorem**: Nyquist rate, aliasing, sinc interpolation reconstruction
- **Quantization**: Uniform quantization, quantization error
- **Filter Design**: Butterworth, Chebyshev I/II, Elliptic, Bessel filters
- **Frequency Response**: Bode plots, magnitude & phase response
- **Pole-Zero Analysis**: Stability criteria, unit circle, j*ω axis
- **Laplace Transform**: s-plane analysis, ROC, transfer functions H(s)
- **Z-Transform**: z-plane analysis, discrete-time systems, H(z)
- **Spatial Filtering**: 2D convolution, image blurring, sharpening, edge detection (Sobel)
- **IIR Filtering**: Low-pass smoothing filter on hand landmarks (applied in real-time!)

---

## Setup

### Prerequisites
- Python 3.9–3.12
- Webcam

### Installation

```bash
# Clone the repository
git clone <repo-link>
cd Gesture_Signal_Studio

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Download Model File
```bash
curl -o hand_landmarker.task -L https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

---

## Usage

```bash
# Activate virtual environment first
venv\Scripts\activate

# Run the application
python main.py
```

### Keyboard Shortcuts
- `1`–`9`: Switch between modes
- `Q`: Quit

### Testing Individual Engines
Each engine module can be run standalone to see matplotlib demonstrations:
```bash
python signal_engine.py
python convolution_engine.py
python fourier_engine.py
python sampling_engine.py
python filter_engine.py
python transform_engine.py
```

---

## Project Structure

```
Gesture_Signal_Studio/
├── main.py                 # Main entry point — wires everything together
├── hand_tracker.py         # MediaPipe hand tracking + gesture detection
├── gesture_mapping.py      # Gesture → DSP parameter mapping
├── signal_engine.py        # Mode 1: Waveform generation & operations
├── convolution_engine.py   # Mode 2: Convolution computation & animation
├── fourier_engine.py       # Mode 3: FFT, DFT, Fourier series
├── sampling_engine.py      # Mode 4: Sampling, reconstruction, aliasing
├── filter_engine.py        # Mode 5: Filter design & analysis
├── transform_engine.py     # Mode 6: Laplace & Z-transform
├── image_engine.py         # Mode 8 & 9: Spatial image convolution
├── audio_dsp.py            # Real-time audio filtering
├── gui/
│   ├── main_window.py      # PySide6 main window
│   ├── plot_widgets.py     # Matplotlib-embedded signal plots
│   ├── video_widget.py     # Camera feed display
│   └── style.qss           # Dark theme stylesheet
├── workers/
│   ├── video_worker.py     # Camera + MediaPipe QThread
│   └── audio_worker.py     # Audio stream QThread
├── hand_landmarker.task    # MediaPipe model file
└── requirements.txt        # Python dependencies
```

---

## Technologies

- **MediaPipe** — Hand landmark detection
- **OpenCV** — Camera capture & frame processing
- **NumPy / SciPy** — Signal processing computation
- **PySide6** — GUI framework
- **Matplotlib** — Real-time signal visualization
- **sounddevice** — Audio I/O

---

## Authors

Built for the 2-2 Linear Signal & Systems Lab.
