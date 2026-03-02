import albumentations as A
import torchvision.transforms
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset
from glob import glob
from PIL import Image
import numpy as np
import json
import math

from base import BaseDataLoader
from utils import util


class Pose300WExtendDataset(Dataset):
    """
    This is the combination of the 300W_LP and 300WLPA_2D dataset.
    See datasets' details in data_sets.py
    """

    def __init__(self, data_path, degree_range, transform=None):
        # 300W_LP Dataset
        self.image_300WLP_files = sorted(glob(data_path + "/300W_LP/*/*.jpg")) + sorted(
            glob(data_path + "/300W_LP/300W_LP_mask_glasses//*/*.jpg"))
        self.annotation_300WLP_files = [file.replace("jpg", "json") for file in self.image_300WLP_files]

        # 300W_LP_mask Dataset
        self.image_300WLPA_mask_files = sorted(glob(data_path + "/300WLPA_mask/*/*.jpg"))
        self.annotation_300WLPA_mask_files = [file.replace("jpg", "json") for file in self.image_300WLPA_mask_files]

        # 300WLPA_2d Dataset
        self.image_300WLPA_files = sorted(glob(data_path + "/300WLPA_2d/*/*.jpg"))
        self.annotation_300WLPA_files = [file.replace("jpg", "json") for file in self.image_300WLPA_files]

        # self.image_files = self.image_300WLP_files + self.image_300WLPA_files + self.image_300WLP_mask_files
        # self.annotation_files = self.annotation_300WLP_files + self.annotation_300WLPA_files + self.annotation_300WLP_mask_files
        self.image_files = self.image_300WLPA_mask_files
        self.annotation_files = self.annotation_300WLPA_mask_files
        print(f"Done load {len(self.image_files)} samples")
        assert len(self.image_files) == len(self.annotation_files)

        self.transform = transform
        self.degree_range = degree_range

    def __len__(self):
        return len(self.image_files)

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
        image = util.crop_face(image, x_min, y_min, x_max, y_max)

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


class BIWIDataset(Dataset):

    def __init__(self, data_path, degree_range, transform=None):
        self.face_annotation_files = sorted(glob(data_path + '/*/*_rgb.txt'))
        self.image_files = [p.replace('.txt', '.png') for p in self.face_annotation_files]
        print(f"Done loading {len(self.image_files)} samples.")
        self.annotation_files = [p.replace('_rgb.txt', '_pose.txt') for p in self.face_annotation_files]

        self.degree_range = degree_range
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image = Image.open(self.image_files[idx])
        image = image.convert('RGB')

        # loosely crop face
        x_min, y_min, x_max, y_max = util.get_face_box_biwi(image, self.face_annotation_files[idx])
        image = util.crop_face(image, x_min, y_min, x_max, y_max)

        # get head pose angles
        yaw, pitch, roll = util.get_angle_biwi(self.annotation_files[idx])

        # discretize degree values to bins {-99,-96,...,0,3,...,99} (66 bins)
        bins = np.array(self.degree_range)
        binned_labels = np.digitize([yaw, pitch, roll], bins) - 1
        continuous_labels = np.array([yaw, pitch, roll]).astype(np.float32)

        image = np.array(image)
        if self.transform is not None:
            image = self.transform(image=image)['image']

        return image, binned_labels, continuous_labels


class BIWIDataLoader(BaseDataLoader):

    def __init__(self, data_dir, batch_size, shuffle=True, validation_split=0.0, num_workers=0, training=True):
        trsfm = A.Compose([
            A.Resize(224, 224),
            # A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            A.Normalize(mean=[0., 0., 0.], std=[1., 1., 1.]),
            ToTensorV2()
        ])
        self.data_dir = data_dir
        self.dataset = BIWIDataset(self.data_dir, degree_range=range(-99, 99, 3), transform=trsfm)
        super().__init__(self.dataset, batch_size, shuffle, validation_split, num_workers)


class Pose300WExtentDataLoader(BaseDataLoader):

    def __init__(self, data_dir, batch_size, shuffle=True, validation_split=0.0, num_workers=0, training=True):
        trsfm = A.Compose([
            A.Resize(224, 224),
            A.Lambda(image=util.random_padding, p=1),
            A.Downscale(scale_min=0.9, scale_max=0.99, p=0.3),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.ColorJitter(brightness=(0.8, 1.2), contrast=(0.7, 1.3), saturation=(0.5, 1.2), hue=(-0.05, 0.05), p=0.3),
            # A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

        self.data_dir = data_dir
        self.dataset = Pose300WExtendDataset(self.data_dir, degree_range=range(-99, 99, 3), transform=trsfm)
        super().__init__(self.dataset, batch_size, shuffle, validation_split, num_workers)


if __name__ == '__main__':
    # test_loader = BIWIDataLoader("/home/vietnv/1t2/dev/headpose/hopenet/datasets/hpdb", 1)
    data_loader = Pose300WExtentDataLoader("/home/tuanla/workspace/dataset", 1, shuffle=True)

    for i in range(10, 20):
        image = data_loader.dataset[i][0].permute(1, 2, 0).contiguous().detach().numpy()
        yaw, pitch, roll = data_loader.dataset[i][2]
        image = util.draw_axis(image, yaw, pitch, roll)
        util.show(image)
