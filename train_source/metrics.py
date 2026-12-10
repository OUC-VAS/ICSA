import numpy as np
import torch
from sklearn import metrics


def calculate_metrics_for_train(label, output):
    if output.size(1) == 2:
        prob = torch.softmax(output, dim=1)[:, 1]
    else:
        prob = output

    # Accuracy
    _, prediction = torch.max(output, 1)
    correct = (prediction == label).sum().item()
    accuracy = correct / prediction.size(0)

    # Average Precision
    y_true = label.cpu().detach().numpy()
    y_pred = prob.cpu().detach().numpy()
    ap = metrics.average_precision_score(y_true, y_pred)

    # A single-class batch has no ROC curve, but its accuracy and AP are defined.
    if np.unique(y_true).size < 2:
        return None, None, accuracy, ap
    fpr, tpr, _ = metrics.roc_curve(y_true, y_pred, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    eer = fpr[np.nanargmin(np.abs(1 - tpr - fpr))]

    return auc, eer, accuracy, ap


class Recorder:
    def __init__(self):
        self.sum = 0
        self.num = 0

    def update(self, item, num=1):
        if item is not None:
            self.sum += item * num
            self.num += num

    def average(self):
        if self.num == 0:
            return None
        return self.sum / self.num

    def clear(self):
        self.sum = 0
        self.num = 0


def parse_metric_for_print(metric_dict):
    if metric_dict is None:
        return "\n"
    lines = ["", "Best metrics by dataset"]
    for name, values in metric_dict.items():
        if name == "avg":
            for metric, value in values.items():
                if metric == "dataset_dict":
                    lines.extend(f"{domain}: {score}" for domain, score in value.items())
                else:
                    lines.append(f"avg {metric}: {value}")
        else:
            scores = " ".join(f"{metric}={value}" for metric, value in values.items())
            lines.append(f"{name}: {scores}")
    return "\n".join(lines)


def get_test_metrics(y_pred, y_true, img_names):
    def get_video_metrics(image, pred, label):
        # Use the parent folder as the video ID, as in the original source protocol.
        grouped = {}
        for path, score, target in np.stack((image, pred, label), axis=1):
            video_id = path.replace("\\", "/").split("/")[-2]
            total, positives, count = grouped.get(video_id, (0.0, 0, 0))
            grouped[video_id] = (total + float(score), positives + int(target), count + 1)
        new_pred = [total / count for total, _, count in grouped.values()]
        new_label = [int(positives / count) for _, positives, count in grouped.values()]
        fpr, tpr, thresholds = metrics.roc_curve(new_label, new_pred)
        v_auc = metrics.auc(fpr, tpr)
        fnr = 1 - tpr
        v_eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
        return v_auc, v_eer

    y_pred = y_pred.squeeze()
    # auc
    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_pred, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    # eer
    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    # ap
    ap = metrics.average_precision_score(y_true, y_pred)
    # acc
    prediction_class = (y_pred > 0.5).astype(int)
    correct = (prediction_class == np.clip(y_true, a_min=0, a_max=1)).sum().item()
    acc = correct / len(prediction_class)
    if type(img_names[0]) is not list:
        # calculate video-level auc for the frame-level methods.
        try:
            v_auc, _ = get_video_metrics(img_names, y_pred, y_true)
        except (IndexError, ValueError) as e:
            print(e)
            v_auc = auc
    else:
        # video-level methods
        v_auc = auc

    return {
        "acc": acc,
        "auc": auc,
        "eer": eer,
        "ap": ap,
        "pred": y_pred,
        "video_auc": v_auc,
        "label": y_true,
    }
