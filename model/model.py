import torch
import torch.nn as nn
import torch.nn.functional as F
from base import BaseModel, MobileNetV2


class HopeNet(BaseModel):

    def __init__(self, num_classes, device, dropout=0.2):
        super(HopeNet, self).__init__()
        self.backbone = MobileNetV2(pretrained=True)

        self.yaw_dropout = nn.Dropout(dropout)
        self.yaw_linear = nn.Linear(1280, num_classes)

        self.pitch_dropout = nn.Dropout(dropout)
        self.pitch_linear = nn.Linear(1280, num_classes)

        self.roll_dropout = nn.Dropout(dropout)
        self.roll_linear = nn.Linear(1280, num_classes)

        with torch.no_grad():
            self.degree_range = torch.Tensor([range(-99, 99, 3)]).to(device)

    def forward(self, x, training=False):
        x = self.backbone(x)

        # Classifier yaw
        yaw = self.yaw_dropout(x)
        yaw = self.yaw_linear(yaw)

        # Classifier pitch
        pitch = self.pitch_dropout(x)
        pitch = self.pitch_linear(pitch)

        # Classifier roll
        roll = self.roll_dropout(x)
        roll = self.roll_linear(roll)

        if not training:
            yaw = torch.sum(F.softmax(yaw, dim=1) * self.degree_range, 1)
            pitch = torch.sum(F.softmax(pitch, dim=1) * self.degree_range, 1)
            roll = torch.sum(F.softmax(roll, dim=1) * self.degree_range, 1)

        return yaw, pitch, roll


if __name__ == '__main__':
    model = HopeNet(num_classes=66, device='cpu')
    inp = torch.ones((1, 3, 224, 224))
    output = model(inp, training=True)
    yaw, pitch, roll = output
    print(yaw.shape, pitch.shape, roll.shape)
