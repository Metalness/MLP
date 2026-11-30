from nn import Network
import numpy as np

def load_data(path):
    with np.load(path) as f:
        x_train, y_train = f['x_train'], f['y_train']
        x_test, y_test = f['x_test'], f['y_test']
        return (x_train, y_train), (x_test, y_test)

(x_train, y_train), (x_test, y_test) = load_data('./mnist.npz')

X_train = (x_train.reshape(60000, 784) / 255.0).T  # shape: (784, 60000)
X_test = (x_test.reshape(10000, 784) / 255.0).T    # shape: (784, 10000)

Y_train = np.eye(10)[y_train].T                    # shape: (10, 60000)
Y_test = np.eye(10)[y_test].T                      # shape: (10, 10000)


nn = Network((784, 128, 64, 10), types=("relu", "relu", "softmax"), loss_type="cross_entropy", rng_seed=12345)
nn.train_minibatch_sgd((X_train, Y_train), epochs=13, learning_rate=2.85, batch_size=64)

test_result = nn.forward(X_test)[0]
predictions = np.argmax(test_result, axis=0)
true_digits = np.argmax(Y_test, axis=0)

accuracy = np.mean(predictions == true_digits) * 100
print(f"Test Accuracy: {accuracy:.2f}%")


#AI GENERATED CODE AHEAD
import tkinter as tk


def launch_28x28_pad(network):
    root = tk.Tk()
    root.title("28x28 Direct Grid")

    scale = 14  # each MNIST pixel is a 14x14 square on screen
    grid = np.zeros((28, 28), dtype=float)

    canvas = tk.Canvas(root, width=28 * scale, height=28 * scale, bg="black")
    canvas.pack(pady=10)

    def draw_guide():
        # Faint dashed box showing the center 20x20 area where MNIST digits live
        margin = 4 * scale
        canvas.create_rectangle(
            margin, margin, 28 * scale - margin, 28 * scale - margin,
            outline="#333333", dash=(4, 4)
        )

    draw_guide()

    def paint(event):
        gx, gy = event.x // scale, event.y // scale
        # Soft 3x3 brush directly on the 28x28 grid
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = gx + dx, gy + dy
                if 0 <= nx < 28 and 0 <= ny < 28:
                    val = 1.0 if (dx == 0 and dy == 0) else 0.55
                    if val > grid[ny, nx]:
                        grid[ny, nx] = val
                        c = int(val * 255)
                        color = f"#{c:02x}{c:02x}{c:02x}"
                        canvas.create_rectangle(
                            nx * scale, ny * scale,
                            (nx + 1) * scale, (ny + 1) * scale,
                            fill=color, outline=""
                        )

    def clear():
        grid.fill(0.0)
        canvas.delete("all")
        draw_guide()
        label.config(text="Draw inside the dashed box!")

    def predict():
        probs, _, _ = network.forward(grid.reshape(784, 1))
        probs = probs.flatten()
        top3 = np.argsort(probs)[::-1][:3]
        text = " | ".join([f"{d}: {probs[d]*100:.1f}%" for d in top3])
        label.config(text=f"Top 3 →  {text}")

    canvas.bind("<B1-Motion>", paint)
    canvas.bind("<Button-1>", paint)

    btn_frame = tk.Frame(root)
    btn_frame.pack()
    tk.Button(btn_frame, text="Predict", command=predict, width=12).pack(side=tk.LEFT, padx=5)
    tk.Button(btn_frame, text="Clear", command=clear, width=12).pack(side=tk.LEFT, padx=5)

    label = tk.Label(root, text="Draw inside the dashed box!", font=("Arial", 13))
    label.pack(pady=10)

    root.mainloop()

# Call after training:
launch_28x28_pad(nn)

