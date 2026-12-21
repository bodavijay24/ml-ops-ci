# Import modules and packages
import tensorflow as tf
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# Functions and procedures
def plot_predictions(train_data, train_labels, test_data, test_labels, predictions):
    """
    Plots training data, test data and predictions.
    """

    plt.figure(figsize=(6, 5))

    # Plot training data in blue
    plt.scatter(
        np.asarray(train_data).flatten(),
        np.asarray(train_labels).flatten(),
        c="b",
        label="Training data"
    )

    # Plot test data in green
    plt.scatter(
        np.asarray(test_data).flatten(),
        np.asarray(test_labels).flatten(),
        c="g",
        label="Testing data"
    )

    # Plot predictions in red
    plt.scatter(
        np.asarray(test_data).flatten(),
        np.asarray(predictions).flatten(),
        c="r",
        label="Predictions"
    )

    # Show legend
    plt.legend(shadow=True)

    # Set grid
    plt.grid(
        which="major",
        c="#cccccc",
        linestyle="--",
        alpha=0.5
    )

    # Set title and labels
    plt.title("Model Results", fontsize=14)
    plt.xlabel("X axis values", fontsize=11)
    plt.ylabel("Y axis values", fontsize=11)

    # Save plot
    plt.savefig("model_results.png", dpi=120)
    plt.close()


def mae(y_test, y_pred):
    """
    Calculates mean absolute error.
    """

    y_test = np.asarray(y_test).flatten()
    y_pred = np.asarray(y_pred).flatten()

    return np.mean(np.abs(y_test - y_pred))


def mse(y_test, y_pred):
    """
    Calculates mean squared error.
    """

    y_test = np.asarray(y_test).flatten()
    y_pred = np.asarray(y_pred).flatten()

    return np.mean(np.square(y_test - y_pred))


# Check TensorFlow version
print("TensorFlow version:", tf.__version__)


# Create features
X = np.arange(
    -100,
    100,
    4,
    dtype=np.float32
).reshape(-1, 1)

# Create labels
y = np.arange(
    -90,
    110,
    4,
    dtype=np.float32
)


# Split data into train and test sets
X_train = X[:40]
y_train = y[:40]

X_test = X[40:]
y_test = y[40:]


# Verify input dimensions
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("\nInput Shape:", input_shape)
print("Output Shape:", output_shape)


# Set random seed
tf.keras.utils.set_random_seed(42)


# Create model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(1),
    tf.keras.layers.Dense(1)
])


# Compile model
model.compile(
    loss=tf.keras.losses.MeanAbsoluteError(),
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.01
    ),
    metrics=["mae"]
)


# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=100,
    verbose=1
)


# Make predictions
y_preds = model.predict(X_test).flatten()


# Plot predictions
plot_predictions(
    train_data=X_train,
    train_labels=y_train,
    test_data=X_test,
    test_labels=y_test,
    predictions=y_preds
)


# Calculate model metrics
mae_1 = np.round(
    float(mae(y_test, y_preds)),
    2
)

mse_1 = np.round(
    float(mse(y_test, y_preds)),
    2
)

print(
    f"\nMean Absolute Error = {mae_1}, "
    f"Mean Squared Error = {mse_1}."
)


# Write metrics to file
with open("metrics.txt", "w") as outfile:
    outfile.write(
        f"Mean Absolute Error = {mae_1}, "
        f"Mean Squared Error = {mse_1}.\n"
    )


# Plot training loss
plt.figure(figsize=(6, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Absolute Error")

plt.legend()
plt.grid(True)

plt.savefig("training_loss.png", dpi=120)
plt.close()


print("\nModel execution completed successfully.")
print("Generated files:")
print("1. model_results.png")
print("2. training_loss.png")
print("3. metrics.txt")
