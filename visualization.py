import matplotlib.pyplot as plt


def show_train(history):
    accuracy = history.history.get("accuracy", history.history.get("acc"))

    if accuracy is not None:
        plt.plot(history.epoch, accuracy, "r", label="Training accuracy")
        plt.title("Training accuracy")
        plt.legend()
        plt.figure()

    plt.plot(
        history.epoch, history.history["loss"], "b", label="Training loss"
    )
    plt.title("Training loss")
    plt.legend()
    plt.show()
