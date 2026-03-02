import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiLoss(nn.Module):
    def __init__(self, device, classes, alpha=1.0):
        """
        Multi-loss is weighted sum of cross entropy loss and MSE loss
        :param device: device which loss belongs to
        :param classes: list of output classes
        :param alpha: weight of MSE loss
        """
        super(MultiLoss, self).__init__()
        self.cross_entropy = nn.CrossEntropyLoss().to(device)
        self.bce_with_logit = nn.BCEWithLogitsLoss().to(device)
        self.mse = nn.MSELoss().to(device)
        self.softmax = nn.Softmax(dim=1).to(device)

        self.device = device
        self.classes = torch.Tensor(classes).to(device)
        self.alpha = alpha

    def forward(self, y_predicted, binned_labels, continuous_labels):
        yaw_pred, pitch_pred, roll_pred = y_predicted
        bs, n_yaw_bin = yaw_pred.shape
        n_pitch_bin = pitch_pred.shape[1]
        n_roll_bin = roll_pred.shape[1]

        with torch.no_grad():
            yaw_binned_idx = binned_labels[:, 0]
            yaw_binned = torch.zeros(bs, n_yaw_bin)
            for i in range(bs):
                yaw_binned[i][yaw_binned_idx[i]] = 1
            yaw_binned = yaw_binned.to(self.device)

            pitch_binned_idx = binned_labels[:, 1]
            pitch_binned = torch.zeros(bs, n_pitch_bin)
            for i in range(bs):
                pitch_binned[i][pitch_binned_idx[i]] = 1
            pitch_binned = pitch_binned.to(self.device)

            roll_binned_idx = binned_labels[:, 2]
            roll_binned = torch.zeros(bs, n_roll_bin)
            for i in range(bs):
                roll_binned[i][roll_binned_idx[i]] = 1
            roll_binned = roll_binned.to(self.device)

            # Continuous labels
            yaw_continuous = continuous_labels[:, 0]
            pitch_continuous = continuous_labels[:, 1]
            roll_continuous = continuous_labels[:, 2]

        bce_loss_yaw = self.bce_with_logit(yaw_pred, yaw_binned)
        bce_loss_pitch = self.bce_with_logit(pitch_pred, pitch_binned)
        bce_loss_roll = self.bce_with_logit(roll_pred, roll_binned)

        # calculate weighted sum of all classes
        yaw_softmax = self.softmax(yaw_pred)
        pitch_softmax = self.softmax(pitch_pred)
        roll_softmax = self.softmax(roll_pred)

        yaw_continuous_pred = torch.sum(yaw_softmax * self.classes, 1)
        pitch_continuous_pred = torch.sum(pitch_softmax * self.classes, 1)
        roll_continuous_pred = torch.sum(roll_softmax * self.classes, 1)

        # MSE loss
        mse_loss_yaw = self.mse(yaw_continuous_pred, yaw_continuous)
        mse_loss_pitch = self.mse(pitch_continuous_pred, pitch_continuous)
        mse_loss_roll = self.mse(roll_continuous_pred, roll_continuous)

        yaw_loss = bce_loss_yaw + self.alpha * mse_loss_yaw
        pitch_loss = bce_loss_pitch + self.alpha * mse_loss_pitch
        roll_loss = bce_loss_roll + self.alpha * mse_loss_roll

        loss = yaw_loss + pitch_loss + roll_loss
        return loss, [yaw_loss, pitch_loss, roll_loss]


if __name__ == '__main__':
    loss_function = MultiLoss('cpu', list(range(-99, 99, 3)))
    # _, binned_labels, continuous_labels = create_samples()
    # yaw, pitch, roll = output
    # print(yaw.shape)

    yaw = torch.randn((1, 66))
    pitch = torch.randn((1, 66))
    roll = torch.randn((1, 66))
    output = (yaw, pitch, roll)
    binned_labels = torch.LongTensor(np.random.randint(0, 67, (1, 3)))
    continuous_labels = torch.randn((1, 3))
    loss, log_losses = loss_function(output, binned_labels, continuous_labels)
    print(loss)
