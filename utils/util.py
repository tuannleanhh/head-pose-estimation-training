import json

import matplotlib.pyplot as plt
import torch
import pandas as pd
import cv2
import numpy as np
from pathlib import Path
from itertools import repeat
from collections import OrderedDict
from numpy import cos, sin


def crop_face(img, x_min, y_min, x_max, y_max):
    k = np.random.random_sample() * 0.3 + 0.1
    face_pad_w = k * (x_max - x_min)
    face_pad_h = k * (y_max - y_min)
    x_min = x_min - face_pad_w
    y_min = y_min - (face_pad_h + 0.1 * face_pad_h)
    x_max = x_max + face_pad_w
    y_max = y_max + face_pad_h

    return img.crop((int(x_min), int(y_min), int(x_max), int(y_max)))


def random_padding(image, **kwargs):
    pad_type = np.random.randint(0, 2)
    h, w, c = image.shape
    if pad_type == 0:
        k = np.random.randint(h / 6, h / 3)
        pad = np.zeros([k, w, c], np.uint8)
    else:
        k = np.random.randint(w / 6, w / 3)
        pad = np.zeros([h, k, c], np.uint8)

    if np.random.randint(0, 2) == 0:
        img_pad = np.concatenate((image, pad), axis=pad_type)
    else:
        img_pad = np.concatenate((pad, image), axis=pad_type)
    img_pad = cv2.resize(img_pad, (224, 224))

    return img_pad


def get_angle_biwi(txt_file):
    pose_annot = open(txt_file, 'r')
    R = []
    for line in pose_annot:
        line = line.strip('\n').split(' ')
        l = []
        if line[0] != '':
            for nb in line:
                if nb == '':
                    continue
                l.append(float(nb))
            R.append(l)

    R = np.array(R)
    T = R[3, :]
    R = R[:3, :]
    pose_annot.close()
    R = np.transpose(R)

    roll = -np.arctan2(R[1][0], R[0][0]) * 180 / np.pi
    yaw = -np.arctan2(-R[2][0], np.sqrt(R[2][1] ** 2 + R[2][2] ** 2)) * 180 / np.pi
    pitch = np.arctan2(R[2][1], R[2][2]) * 180 / np.pi

    return yaw, pitch, roll


def get_face_box_biwi(image, txt_file):
    bbox = open(txt_file, 'r')
    line = bbox.readline().split(' ')
    if len(line) < 4:
        x_min, y_min, x_max, y_max = 0, 0, image.size[0], image.size[1]
    else:
        x_min, y_min, x_max, y_max = [float(line[0]), float(line[1]), float(line[2]), float(line[3])]
    bbox.close()

    return x_min, y_min, x_max, y_max


def show(image, label=None):
    plt.imshow(image)
    plt.xlabel(label)
    plt.show()


def draw_axis(img, yaw, pitch, roll, tdx=None, tdy=None, size=100, line_width=3):
    pitch = pitch * np.pi / 180
    yaw = -(yaw * np.pi / 180)
    roll = roll * np.pi / 180

    if tdx is not None and tdy is not None:
        tdx = tdx
        tdy = tdy
    else:
        height, width = img.shape[:2]
        tdx = width / 2
        tdy = height / 2

    # X-Axis pointing to right. drawn in red
    x1 = size * (cos(yaw) * cos(roll)) + tdx
    y1 = size * (cos(pitch) * sin(roll) + cos(roll) * sin(pitch) * sin(yaw)) + tdy

    # Y-Axis | drawn in green
    #        v
    x2 = size * (-cos(yaw) * sin(roll)) + tdx
    y2 = size * (cos(pitch) * cos(roll) - sin(pitch) * sin(yaw) * sin(roll)) + tdy

    # Z-Axis (out of the screen) drawn in blue
    x3 = size * (sin(yaw)) + tdx
    y3 = size * (-cos(yaw) * sin(pitch)) + tdy

    img = img.astype(np.uint8)

    cv2.line(img, (int(tdx), int(tdy)), (int(x1), int(y1)), (0, 0, 255), line_width)
    cv2.line(img, (int(tdx), int(tdy)), (int(x2), int(y2)), (0, 255, 0), line_width)
    cv2.line(img, (int(tdx), int(tdy)), (int(x3), int(y3)), (255, 0, 0), line_width)

    return img


def ensure_dir(dirname):
    dirname = Path(dirname)
    if not dirname.is_dir():
        dirname.mkdir(parents=True, exist_ok=False)


def read_json(fname):
    fname = Path(fname)
    with fname.open('rt') as handle:
        return json.load(handle, object_hook=OrderedDict)


def write_json(content, fname):
    fname = Path(fname)
    with fname.open('wt') as handle:
        json.dump(content, handle, indent=4, sort_keys=False)


def inf_loop(data_loader):
    ''' wrapper function for endless data loader. '''
    for loader in repeat(data_loader):
        yield from loader


def prepare_device(n_gpu_use):
    """
    setup GPU device if available. get gpu device indices which are used for DataParallel
    """
    n_gpu = torch.cuda.device_count()
    if n_gpu_use > 0 and n_gpu == 0:
        print("Warning: There\'s no GPU available on this machine,"
              "training will be performed on CPU.")
        n_gpu_use = 0
    if n_gpu_use > n_gpu:
        print(f"Warning: The number of GPU\'s configured to use is {n_gpu_use}, but only {n_gpu} are "
              "available on this machine.")
        n_gpu_use = n_gpu
    device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
    list_ids = list(range(n_gpu_use))
    return device, list_ids


class MetricTracker:
    def __init__(self, *keys, writer=None):
        self.writer = writer
        self._data = pd.DataFrame(index=keys, columns=['total', 'counts', 'average'])
        self.reset()

    def reset(self):
        for col in self._data.columns:
            self._data[col].values[:] = 0

    def update(self, key, value, n=1):
        if self.writer is not None:
            self.writer.add_scalar(key, value)
        self._data.total[key] += value * n
        self._data.counts[key] += n
        self._data.average[key] = self._data.total[key] / self._data.counts[key]

    def avg(self, key):
        return self._data.average[key]

    def result(self):
        return dict(self._data.average)
