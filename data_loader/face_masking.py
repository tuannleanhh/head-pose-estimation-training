import os
import random

import cv2
import numpy as np
import scipy.io
from PIL import Image
from glob import glob
from tqdm import tqdm
import json
import math


# from utils import util
import utils


class FaceMasker:
    def __init__(self, mask_name='default'):
        self.num_pts = 9
        self.tri_mask_idx = [[0, 1, 3], [3, 1, 4], [3, 4, 6], [6, 4, 7], [4, 7, 8],
                             [4, 5, 8], [1, 5, 4], [1, 2, 5]]
        self.load_mask()

    def load_mask(self):
        # name = random.choice(['default', 'n95'])
        name = 'n95'
        if name == 'default':
            self.image_mask =cv2.imread('/home/tuanla/workspace/head_pose_estimation/data_loader/mask_images/mask.png',
                                         cv2.IMREAD_UNCHANGED)
            self.pt_mask = np.array([(30, 12), (125, 5), (220, 12), (20, 80), (125, 80),
                                     (230, 80), (65, 140), (125, 160), (185, 140)])
            self.tri_face_idx = [[1, 28, 3], [3, 28, 30], [3, 30, 5], [5, 30, 8],
                                 [30, 8, 11], [30, 13, 11], [28, 13, 30], [28, 15, 13]]
        elif name == 'n95':
            self.image_mask = cv2.imread(
                '/home/tuanla/workspace/head_pose_estimation/data_loader/mask_images/blue-mask.png',
                cv2.IMREAD_UNCHANGED)
            self.pt_mask = np.array([(5, 15), (110, 15), (210, 15), (5, 100), (110, 90),
                                     (210, 100), (45, 160), (110, 200), (170, 160)])
            self.tri_face_idx = [[1, 28, 3], [3, 28, 51], [3, 51, 5], [5, 51, 8], [51, 8, 11],
                                 [51, 13, 11], [28, 13, 51], [28, 15, 13]]

        # self.image_mask = cv2.cvtColor(self.image_mask, cv2.COLOR_BGRA2RGBA)
        self.get_tri_mask_points()

    def get_tri_mask_points(self):
        self.tri_mask = np.zeros((len(self.tri_mask_idx), 6), dtype=np.float32)
        for i in range(len(self.tri_mask_idx)):
            self.tri_mask[i] = self.pt_mask[self.tri_mask_idx[i]].ravel()

    def get_tri_face_points(self, shape_pts):
        tri_face = np.zeros((len(self.tri_face_idx), 6), dtype=np.float32)
        for i in range(len(self.tri_face_idx)):
            for j in range(3):
                pt = shape_pts[self.tri_face_idx[i][j]]

                tri_face[i, [j + j, j + j + 1]] = pt[0], pt[1]
        return tri_face

    def wear_mask_to_face(self, image, face_shape):
        self.load_mask()
        tri_face = self.get_tri_face_points(face_shape)
        image_face = Image.fromarray(image)

        print(zip(self.tri_mask, tri_face))

        for pts1, pts2 in zip(self.tri_mask, tri_face):
            pts1 = pts1.copy().reshape(3, 2)
            pts2 = pts2.copy().reshape(3, 2)

            rect1 = cv2.boundingRect(pts1)
            pts1[:, 0] = pts1[:, 0] - rect1[0]
            pts1[:, 1] = pts1[:, 1] - rect1[1]

            croped_tri_mask = self.image_mask[rect1[1]:rect1[1] + rect1[3], rect1[0]:rect1[0] + rect1[2]]

            rect2 = cv2.boundingRect(pts2)
            pts2[:, 0] = pts2[:, 0] - rect2[0]
            pts2[:, 1] = pts2[:, 1] - rect2[1]

            mask_croped = np.zeros((rect2[3], rect2[2]), np.uint8)
            cv2.fillConvexPoly(mask_croped, pts2.astype(np.int32), 255)

            M = cv2.getAffineTransform(pts1, pts2)
            warped = cv2.warpAffine(croped_tri_mask, M, (rect2[2], rect2[3]))
            warped = cv2.bitwise_and(warped, warped, mask=mask_croped)

            warped = Image.fromarray(warped)
            image_face.paste(warped, (rect2[0], rect2[1]), warped)

        return np.array(image_face)

    # TODO: Create a add_new_mask function tool.
    # TODO: Create a wear_glasses_to_face function tool.


def wear_mask_to_300wlp():
    for dir in ['AFW', 'HELEN', 'IBUG', 'LFPW']:
        img_paths = glob(f'/home/vietnv/1t2/dev/headpose/hopenet/datasets/300W_LP/{dir}/*.jpg')
        land_paths = [p.replace(f'/{dir}/', f'/landmarks/{dir}/').replace('.jpg', '_pts.mat') for p in img_paths]
        angle_paths = [p.replace('.jpg', '.mat') for p in img_paths]
        perm = list(range(len(img_paths)))
        random.shuffle(perm)
        img_paths = [img_paths[i] for i in perm]  # [:3000]
        land_paths = [land_paths[i] for i in perm]  # [:3000]
        angle_paths = [angle_paths[i] for i in perm]

        for p, p_land, p_angle in zip(tqdm(img_paths), land_paths, angle_paths):
            img = cv2.imread(p)
            land = scipy.io.loadmat(p_land)['pts_2d']
            img = masker.wear_mask_to_face(img, land)
            new_p = p.replace(f'/300W_LP/{dir}/', f'/300W_LP_mask/{dir}/')
            new_p = new_p.replace("/home/vietnv/1t2/dev/headpose/hopenet/datasets", "/home/tuanla/workspace/dataset")
            os.makedirs(os.path.dirname(new_p), exist_ok=True)
            cv2.imwrite(new_p, img)

            pitch, yaw, roll = scipy.io.loadmat(p_angle)['Pose_Para'][0][:3]
            landmarks = np.array(land)
            angles = np.array([pitch, yaw, roll])
            json_dict = {
                "landmarks": landmarks.tolist(),
                "angles": angles.tolist()
            }
            json_string = json.dumps(json_dict)
            json_file = open(new_p.replace(".jpg", ".json"), "w")
            json_file.write(json_string)
            break
        break


if __name__ == '__main__':
    masker = FaceMasker()
    for dir in ['AFW']:# , 'HELEN', 'LFPW']:
        img_paths = glob(f'/home/tuanla/workspace/dataset/300WLPA_2d/{dir}/*.jpg')
        annot_paths = [p.replace('.jpg', '.json') for p in img_paths]
        perm = list(range(len(img_paths)))
        # random.shuffle(perm)
        img_paths = [img_paths[i] for i in perm]# [:100000]
        annot_paths = [annot_paths[i] for i in perm]# [:100000]

        for p, p_annot in zip(tqdm(img_paths), annot_paths):
            img = cv2.imread(p)
            with open(p_annot) as annot_file:
                annot = json.load(annot_file)
                land = np.array(annot['landmarks'])
                angles = np.array(annot['angles'])
            img = masker.wear_mask_to_face(img, land)
            new_p = p.replace(f'/300WLPA_2d/{dir}/', f'/300WLPA_mask/{dir}/')
            new_p = new_p.replace("/home/tuanla/workspace/dataset", "/media/1T_SSD1/tuanla/dataset")

            os.makedirs(os.path.dirname(new_p), exist_ok=True)
            cv2.imwrite(new_p, img)

            json_dict = {
                "landmarks": land.tolist(),
                "angles": angles.tolist()
            }
            json_string = json.dumps(json_dict)
            json_file = open(new_p.replace(".jpg", ".json"), "w")
            json_file.write(json_string)

            pitch, yaw, roll = [math.degrees(p) for p in angles]
            img_s = utils.draw_axis(img[:, :, ::-1], yaw, pitch, roll)
            cv2.putText(img_s, f"yaw:{yaw:.2f} pitch:{pitch:.2f} roll:{roll:.2f}", (int(img_s.shape[1] * 0.05), 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
            utils.show(img_s)
            # json_file.close()
        #     break
        # break

        # cv2.destroyAllWindows()
