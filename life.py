import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

ROWS, COLUMNS = 240, 320
SPAWN_PROBABILITY = 0.0001
SPAWN_DENSITY = 100
INITIAL_DENSITY = 0.05
INTERVAL_MS = 10

state = (np.random.random((ROWS, COLUMNS)) < INITIAL_DENSITY).astype(np.uint8)

print(f"Shape: {state.shape} | Alive cells: {int(state.sum())}\n")

def count_neighbors(x):
    """Return an array with the 8-neighbor counts for each cell.
    Uses toroidal wrapping via np.roll so edges wrap around.
    """
    return (
        np.roll(np.roll(x,  1, 0),  1, 1) +  # top-left
        np.roll(x,  1, 0)                 +  # top
        np.roll(np.roll(x,  1, 0), -1, 1) +  # top-right
        np.roll(x, -1, 0)                 +  # bottom
        np.roll(np.roll(x, -1, 0),  1, 1) +  # bottom-left
        np.roll(np.roll(x, -1, 0), -1, 1) +  # bottom-right
        np.roll(x,  1, 1)                 +  # left
        np.roll(x, -1, 1)                    # right
    )

def step(x: np.ndarray, frame: int = 0) -> np.ndarray:
    """Advance one generation of Conway's Life in-place and return x."""
    n = count_neighbors(x)
    born    = (x == 0) & (n == 3)
    survive = (x == 1) & ((n == 2) |  (n == 3))
    
    # Spontaneous generation:
    # If SPAWN_DENSITY > 0 and frame % SPAWN_DENSITY == 0, spawn with higher probability
    spawn = False
    if SPAWN_DENSITY > 0 and frame % SPAWN_DENSITY == 0:
        actual_prob = SPAWN_PROBABILITY * SPAWN_DENSITY
        spawn = (np.random.random(x.shape) < actual_prob)
    
    x[...] = 0
    x[born | survive | spawn] = 1
    return x

if __name__ == "__main__":
    fig, ax = plt.subplots()
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Conway's Game of Life")
    im = ax.imshow(state, cmap="binary", interpolation="nearest", vmin=0, vmax=1)

    paused = {"v": False}  # mutable flag so inner function can modify it

    def on_key(event):
        if event.key == " ":
            paused["v"] = not paused["v"]

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_frame):
        if not paused["v"]:
            step(state, _frame)
            im.set_data(state)
        return (im,)

    ani = FuncAnimation(fig, update, interval=INTERVAL_MS, blit=True)
    plt.show()