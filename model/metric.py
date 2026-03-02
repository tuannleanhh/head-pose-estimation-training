import torch
import torch.nn.functional as F
import numpy as np


def mae(output, continuous_labels, degree_range=range(-99, 99, 3), device=None):
    # degree_range = torch.Tensor(list(degree_range))
    yaw, pitch, roll = output

    yaw_label = continuous_labels[:, 0].float()
    pitch_label = continuous_labels[:, 1].float()
    roll_label = continuous_labels[:, 2].float()

    yaw_pred = torch.sum(F.softmax(yaw, dim=1) * degree_range, 1)
    pitch_pred = torch.sum(F.softmax(pitch, dim=1) * degree_range, 1)
    roll_pred = torch.sum(F.softmax(roll, dim=1) * degree_range, 1)

    yaw_error = torch.sum(torch.abs(yaw_pred - yaw_label)).data
    pitch_error = torch.sum(torch.abs(pitch_pred - pitch_label)).data
    roll_error = torch.sum(torch.abs(roll_pred - roll_label)).data

    return (yaw_error + pitch_error + roll_error) / 3 / continuous_labels.size(0)


if __name__ == '__main__':
    device = 'cuda:0'
    yaw = pitch = roll = torch.randn((10, 66)).to(device)
    output = (yaw, pitch, roll)
    binned_labels = torch.LongTensor(np.random.randint(0, 67, (1, 3))).to(device)
    continuous_labels = torch.randn((10, 3)).to(device)
    degree_range = torch.Tensor((list(range(-99, 99, 3)))).to(device)

    error = mae(output, continuous_labels, degree_range)
    print(error)