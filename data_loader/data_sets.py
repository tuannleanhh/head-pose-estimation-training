import os
import math
import cv2
import json
import numpy as np
from PIL import Image
from glob import glob
import scipy.io as sio
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from utils import util


class Pose300WLPA2DDataset(Dataset):
    """
    The 300WLPA 2D Dataset contains 366,564 images
    Each lines in the annotations (.json) file contains 3 elements
    - The first element (image_path) is the relative path to the image
    - The second element (landmarks) is the 68 pairs of facial landmarks
    - The last element (angles) is the euler angles (pitch, yaw, roll) in radian
    """

    def __init__(self, data_path, degree_range, transform=None):
        self.data_path = data_path
        self.image_files = sorted(glob(data_path + "/*/*.jpg"))
        self.annotation_files = sorted(glob(data_path + "/*/*.json"))
        print(f"* Done loading {len(self.image_files)} samples.")

        self.transform = transform
        self.degree_range = degree_range

    def __len__(self):
        return len(self.image_files)

    @staticmethod
    def crop_face(img, x_min, y_min, x_max, y_max):
        k = np.random.random_sample() * 0.2 + 0.2
        x_min -= 0.6 * k * abs(x_max - x_min)
        y_min -= 2 * k * abs(y_max - y_min)
        x_max += 0.6 * k * abs(x_max - x_min)
        y_max += 0.6 * k * abs(y_max - y_min)
        return img.crop((int(x_min), int(y_min), int(x_max), int(y_max)))

    def __getitem__(self, idx):
        image = Image.open(self.image_files[idx])
        image = image.convert('RGB')

        with open(self.annotation_files[idx]) as annotation_file:
            annotation = json.load(annotation_file)
            landmarks = np.array(annotation['landmarks'])
            angles = np.array(annotation['angles'])

        # Loosely crop the face
        x_min = min(landmarks[:, 0])
        y_min = min(landmarks[:, 1])
        x_max = max(landmarks[:, 0])
        y_max = max(landmarks[:, 1])
        image = self.crop_face(image, x_min, y_min, x_max, y_max)

        # get pose information
        pitch, yaw, roll = [math.degrees(p) for p in angles]

        # discretize degree values to bins {-99,-96,...,0,3,...,99} (66 bins)
        bins = np.array(self.degree_range)
        binned_labels = np.digitize([yaw, pitch, roll], bins) - 1
        continuous_labels = np.array([yaw, pitch, roll]).astype(np.float32)

        image = np.array(image)
        if self.transform is not None:
            image = self.transform(image=image)['image']

        return image, binned_labels, continuous_labels


class Pose300WLPDataset(Dataset):
    """
    The 300W_LP datasets contains 122450 images from 4 subjects and 32359 images had mask and glasses
    The annotations (json file) has to elements:
    - "landmarks": 68 facial landmarks in the type of numpy array and has the shape of (68, 2)
    - "angles": the euler angles (pitch, yaw, roll) in radian
    """

    def __init__(self, data_path, degree_range, transform=None):
        self.origin_image_files = sorted(glob(data_path + "/*/*.jpg"))
        self.glasses_image_files = sorted(glob(data_path + "/300W_LP_glasses/*/*.jpg"))
        self.mask_image_files = sorted(glob(data_path + "/300W_LP_mask/*/*.jpg"))
        self.mask_glasses_image_files = sorted(glob(data_path + "/300W_LP_mask_glasses/*/*.jpg"))
        self.image_files = self.origin_image_files + self.glasses_image_files + self.mask_image_files + self.mask_glasses_image_files
        self.annotation_files = [file.replace("jpg", "json") for file in self.image_files]

        self.degree_range = degree_range
        self.transform = transform

        self.count = 0

    def __len__(self):
        return len(self.image_files)

    @staticmethod
    def crop_face(img, x_min, y_min, x_max, y_max):
        k = np.random.random_sample() * 0.2 + 0.2
        x_min -= 0.6 * k * abs(x_max - x_min)
        y_min -= 2 * k * abs(y_max - y_min)
        x_max += 0.6 * k * abs(x_max - x_min)
        y_max += 0.6 * k * abs(y_max - y_min)
        return img.crop((int(x_min), int(y_min), int(x_max), int(y_max)))

    def __getitem__(self, idx):
        image = Image.open(self.image_files[idx])
        image = image.convert('RGB')

        with open(self.annotation_files[idx]) as annotation_file:
            annotation = json.load(annotation_file)
            landmarks = np.array(annotation['landmarks'])
            angles = np.array(annotation['angles'])

        # Loosely crop faces
        x_min = min(landmarks[:, 0])
        y_min = min(landmarks[:, 1])
        x_max = max(landmarks[:, 0])
        y_max = max(landmarks[:, 1])
        image = self.crop_face(image, x_min, y_min, x_max, y_max)

        # Get euler angles
        pitch, yaw, roll = [math.degrees(p) for p in angles]

        # discretize degree values to bins {-99,-96,...,0,3,...,99} (66 bins)
        bins = np.array(self.degree_range)
        binned_labels = np.digitize([yaw, pitch, roll], bins) - 1
        continuous_labels = np.array([yaw, pitch, roll]).astype(np.float32)

        image = np.array(image)
        if self.transform is not None:
            image = self.transform(image=image)['image']

        return image, binned_labels, continuous_labels


class Pose300WLPMask(Dataset):

    def __init__(self, data_path, transform=None):
        self.image_files = sorted(glob(data_path + "/*/*.jpg"))
        print(f"...Done loading {len(self.image_files)} samples!")
        self.annotation_files = [p.replace(".jpg", ".json") for p in self.image_files]

        self.degree_range = range(-99, 99, 3)
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    @staticmethod
    def crop_face(img, x_min, y_min, x_max, y_max):
        k = np.random.random_sample() * 0.2 + 0.2
        x_min -= 0.6 * k * abs(x_max - x_min)
        y_min -= 2 * k * abs(y_max - y_min)
        x_max += 0.6 * k * abs(x_max - x_min)
        y_max += 0.6 * k * abs(y_max - y_min)
        return img.crop((int(x_min), int(y_min), int(x_max), int(y_max)))

    def __getitem__(self, idx):
        image = Image.open(self.image_files[idx])
        image = image.convert('RGB')

        with open(self.annotation_files[idx], "r") as annotation_file:
            annotation = json.load(annotation_file)
            landmarks = np.array(annotation['landmarks'])
            angles = np.array(annotation['angles'])

        # Loosely crop faces
        x_min = min(landmarks[:, 0])
        y_min = min(landmarks[:, 1])
        x_max = max(landmarks[:, 0])
        y_max = max(landmarks[:, 1])
        image = self.crop_face(image, x_min, y_min, x_max, y_max)

        # Get euler angles
        pitch, yaw, roll = [math.degrees(p) for p in angles]

        # discretize degree values to bins {-99,-96,...,0,3,...,99} (66 bins)
        bins = np.array(self.degree_range)
        binned_labels = np.digitize([yaw, pitch, roll], bins) - 1
        continuous_labels = np.array([yaw, pitch, roll]).astype(np.float32)

        image = np.array(image)
        if self.transform is not None:
            image = self.transform(image=image)['image']

        return image, binned_labels, continuous_labels


if __name__ == '__main__':
    data_path = "/home/tuanla/workspace/dataset/300W_LP_mask"
    dataset = Pose300WLPMask(data_path)

    for i, data in enumerate(dataset):
        if i > 200:
            image = util.draw_axis(data[0], data[2][0], data[2][1], data[2][2])
            util.show(image)
        if i == 220:
            break
