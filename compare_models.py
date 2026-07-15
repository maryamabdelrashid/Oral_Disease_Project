import matplotlib.pyplot as plt
import tensorflow as tf

custom_model = tf.keras.models.load_model("custom_cnn.keras")
mobilenet_model = tf.keras.models.load_model("mobilenetv2.keras")
efficientnet_model = tf.keras.models.load_model("efficientnetb0.keras")

models = [
    "Custom CNN",
    "MobileNetV2",
    "EfficientNetB0"
]

accuracy = [
    76.75,
    79.34,
    89.00
]

loss = [
    0.5897,
    0.5374,
    0.2661
]

parameters = [
    custom_model.count_params() / 1_000_000,
    mobilenet_model.count_params() / 1_000_000,
    efficientnet_model.count_params() / 1_000_000
]

print("\nModel Comparison\n")

print("{:<20} {:<12} {:<12} {:<15}".format(
    "Model",
    "Accuracy",
    "Loss",
    "Parameters(M)"
))

print("-" * 65)

for i in range(len(models)):

    print("{:<20} {:<12.2f} {:<12.4f} {:<15.3f}".format(
        models[i],
        accuracy[i],
        loss[i],
        parameters[i]
    ))


plt.figure(figsize=(7,5))

bars = plt.bar(
    models,
    accuracy,
    color=["steelblue", "orange", "green"]
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy (%)")

for bar in bars:

    y = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        y + 0.5,
        f"{y:.2f}",
        ha="center"
    )

plt.ylim(70, 95)

plt.tight_layout()
plt.show()



plt.figure(figsize=(7,5))

bars = plt.bar(
    models,
    loss,
    color=["steelblue", "orange", "green"]
)

plt.title("Model Loss Comparison")
plt.ylabel("Loss")

for bar in bars:

    y = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        y + 0.01,
        f"{y:.4f}",
        ha="center"
    )

plt.tight_layout()
plt.show()



plt.figure(figsize=(7,5))

bars = plt.bar(
    models,
    parameters,
    color=["steelblue", "orange", "green"]
)

plt.title("Model Parameters Comparison")
plt.ylabel("Million Parameters")

for bar in bars:

    y = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        y + 0.3,
        f"{y:.2f}M",
        ha="center"
    )

plt.tight_layout()
plt.show()