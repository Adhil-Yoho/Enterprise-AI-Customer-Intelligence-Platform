from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)


def evaluate_classifier(
    model,
    X_test,
    y_test,
    positive_label="Yes"
):
    """
    Evaluate a fitted classification pipeline

    Returns:
        A dictionary containing evaluation metrics
    """

    predictions = model.predict(X_test)

    probabilities = None

    if hasattr(model, "predict_proba"):
        class_labels = list(model.classes_)

        if positive_label in class_labels:
            positive_index = class_labels.index(positive_label)
            probabilities = model.predict_proba(X_test)[:, positive_index]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test,
            predictions
        ),
        "precision": precision_score(
            y_test,
            predictions,
            pos_label=positive_label,
            zero_division=0
        ),
        "recall": recall_score(
            y_test,
            predictions,
            pos_label=positive_label,
            zero_division=0
        ),
        "f1_score": f1_score(
            y_test,
            predictions,
            pos_label=positive_label,
            zero_division=0
        )
    }

    if probabilities is not None:
        metrics["roc_auc"] = roc_auc_score(
            y_test,
            probabilities
        )
    else:
        metrics["roc_auc"] = None

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(y_test, predictions))

    print("\nEVALUATION METRICS")

    for metric_name, metric_value in metrics.items():
        if metric_value is not None:
            print(f"{metric_name}: {metric_value:.4f}")
        else:
            print(f"{metric_name}: Not available")

    return metrics
