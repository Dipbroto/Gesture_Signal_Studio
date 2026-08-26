import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import Dict, Any, Tuple

def make_signal(shape: str, width: int, N: int) -> np.ndarray:
    signal = np.zeros(N)

    center = N // 2
    n = np.arange(N) - center

    if shape == 'impulse':
        signal[center] = 1.0

    elif shape == 'rect_pulse':
        start = max(0, center - width // 2)
        end = min(N, center + width // 2 + (width % 2))
        signal[start:end] = 1.0

    elif shape == 'triangle':
        for i in range(N):
            dist = abs(i - center)
            if dist < width:
                signal[i] = 1.0 - (dist / width)

    elif shape == 'exponential':
        decay_factor = 5.0 / width if width > 0 else 1.0
        mask = n >= 0
        signal[mask] = np.exp(-decay_factor * n[mask])

    elif shape == 'gaussian':
        sigma = width / 4.0 if width > 0 else 1.0
        signal = np.exp(-0.5 * (n / sigma) ** 2)

    elif shape == 'sinc':
        scale = width / 4.0 if width > 0 else 1.0
        with np.errstate(divide='ignore', invalid='ignore'):
            signal = np.sin(np.pi * n / scale) / (np.pi * n / scale)
        signal[center] = 1.0

    else:
        raise ValueError(f"Unsupported shape: {shape}")

    return signal

def convolve_signals(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.convolve(x, h, mode='full')

def convolve_manual(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    Nx = len(x)
    Nh = len(h)
    Ny = Nx + Nh - 1
    y = np.zeros(Ny)

    for n in range(Ny):
        sum_val = 0.0
        k_min = max(0, n - Nh + 1)
        k_max = min(Nx - 1, n)

        for k in range(k_min, k_max + 1):
            sum_val += x[k] * h[n - k]
        y[n] = sum_val

    return y

class ConvolutionAnimator:
    def __init__(self, x: np.ndarray, h: np.ndarray):
        self.x = x
        self.h = h
        self.Nx = len(x)
        self.Nh = len(h)
        self.total_steps = self.Nx + self.Nh - 1

        self.current_position = 0

        self.y_full = convolve_signals(self.x, self.h)

    @property
    def is_complete(self) -> bool:
        return self.current_position >= self.total_steps

    def step(self):
        if not self.is_complete:
            self.current_position += 1

    def reset(self):
        self.current_position = 0

    def get_frame(self, position: int = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if position is None:
            position = self.current_position

        position = min(position, self.total_steps - 1)
        position = max(0, position)

        x_pad = np.pad(self.x, (0, self.total_steps - self.Nx))

        h_flipped = np.flip(self.h)

        h_frame = np.zeros(self.total_steps)

        start_idx = max(0, position - self.Nh + 1)
        h_start = max(0, self.Nh - 1 - position)

        len_to_copy = min(self.Nh - h_start, self.total_steps - start_idx)

        if len_to_copy > 0:
            h_frame[start_idx:start_idx+len_to_copy] = h_flipped[h_start:h_start+len_to_copy]

        y_partial = np.zeros(self.total_steps)
        y_partial[:position+1] = self.y_full[:position+1]

        return x_pad, h_frame, y_partial

def get_plot_data(x: np.ndarray, h: np.ndarray, position: int) -> Dict[str, Any]:
    animator = ConvolutionAnimator(x, h)
    x_pad, h_frame, y_partial = animator.get_frame(position)

    overlap = x_pad * h_frame

    return {
        'input': x_pad,
        'kernel': h,
        'kernel_flipped': h_frame,
        'partial_output': y_partial,
        'full_output': animator.y_full,
        'overlap_region': overlap,
        'current_sum': sum(overlap)
    }

if __name__ == "__main__":
    print("Initializing Convolution Engine Demo...")

    N = 30
    x = make_signal('rect_pulse', width=10, N=N)
    h = make_signal('triangle', width=8, N=N)

    x = x[N//2 - 10 : N//2 + 10]
    h = h[N//2 - 10 : N//2 + 10]

    print(f"Input signal length: {len(x)}")
    print(f"Kernel signal length: {len(h)}")

    animator = ConvolutionAnimator(x, h)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8))

    def update(frame):
        ax1.clear()
        ax2.clear()
        ax3.clear()

        data = get_plot_data(x, h, frame)

        n_axis = np.arange(len(data['input']))

        ax1.stem(n_axis, data['input'], linefmt='C0-', markerfmt='C0o', basefmt='k-', label='x[k]')
        ax1.stem(n_axis, data['kernel_flipped'], linefmt='C1-', markerfmt='C1s', basefmt='k-', label=f'h[{frame}-k]')
        ax1.set_title(f"Step 1 & 2: Flip and Shift (position {frame})")
        ax1.set_xlim(-1, animator.total_steps)
        ax1.set_ylim(-0.2, 1.2)
        ax1.legend(loc='upper right')

        ax2.stem(n_axis, data['overlap_region'], linefmt='C2-', markerfmt='C2D', basefmt='k-')
        ax2.set_title(f"Step 3: Multiply overlapping parts (Sum = {data['current_sum']:.2f})")
        ax2.set_xlim(-1, animator.total_steps)
        ax2.set_ylim(-0.2, 1.2)

        n_out = np.arange(animator.total_steps)
        ax3.stem(n_out, data['full_output'], linefmt='k:', markerfmt='k.', basefmt=' ', label='Full y[n]')
        ax3.stem(n_out, data['partial_output'], linefmt='C3-', markerfmt='C3o', basefmt='k-', label='Partial y[n]')
        ax3.set_title("Step 4: Accumulate output y[n]")
        ax3.set_xlim(-1, animator.total_steps)
        ax3.set_ylim(-0.5, max(data['full_output']) * 1.2)
        ax3.legend(loc='upper right')

        plt.tight_layout()

    print(f"Creating animation with {animator.total_steps} frames...")
    ani = animation.FuncAnimation(fig, update, frames=animator.total_steps, interval=200, repeat=True)
    plt.show()
    print("Animation completed.")
