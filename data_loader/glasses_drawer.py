import json

import numpy as np
import scipy.io
from glob import glob
import cv2
import random
import os

from tqdm import tqdm


def distance(p1, p2):
    return np.linalg.norm(p1 - p2).astype(int)


def get_angle(p1, p2):
    return np.arctan((p2[1] - p1[1]) / (p2[0] - p1[0])) * 180 / np.pi


def draw_glasses(img, landmarks):
    left_eye = landmarks[36:42]
    right_eye = landmarks[42:48]
    color = list(np.random.choice(range(256), size=3))
    color = list(map(int, color))
    thinkness_circle = np.random.randint(3, 7)
    thinkness_line = np.random.randint(3, 15)
    is_circle = np.random.choice([True, False])

    left_x_center, left_y_center = np.mean(left_eye, axis=0).astype(int)
    left_radius = distance(left_eye[3], left_eye[0]) / 2 * 1.8
    left_radius = int(left_radius)
    if is_circle:
        cv2.circle(img, (left_x_center, left_y_center), left_radius, color=color, thickness=thinkness_circle)
    else:
        angle = get_angle(left_eye[0], left_eye[3])
        cv2.ellipse(img, center=(left_x_center, left_y_center),
                    axes=(int(1.3 * distance(left_eye[0], left_eye[3])), int(1.6 * distance(left_eye[1], left_eye[5]))),
                    angle=angle,
                    startAngle=0, endAngle=360,
                    color=color,
                    thickness=thinkness_circle)
    point1 = 2 * left_eye[3] - np.array([left_x_center, left_y_center])
    point1 = np.array(point1).astype(int)

    right_x_center, right_y_center = np.mean(right_eye, axis=0).astype(int)
    right_radius = distance(right_eye[3], right_eye[0]) / 2 * 1.8
    right_radius = int(right_radius)
    if is_circle:
        cv2.circle(img, (right_x_center, right_y_center), right_radius, color=color, thickness=thinkness_circle)
    else:
        angle = get_angle(right_eye[3], right_eye[0])
        cv2.ellipse(img, center=(right_x_center, right_y_center),
                    axes=(int(1.3 * distance(left_eye[0], left_eye[3])), int(1.6 * distance(left_eye[1], left_eye[5]))),
                    angle=angle,
                    startAngle=0, endAngle=360, color=color, thickness=thinkness_circle)
    point2 = 2 * right_eye[0] - np.array([right_x_center, right_y_center])
    point2 = np.array(point2).astype(int)

    cv2.line(img, tuple(point1), tuple(point2), color=color, thickness=thinkness_line)
    return img


if __name__ == '__main__':
    for dir in ['AFW', 'HELEN', 'LFPW']:
        img_paths = glob(f'/home/tuanla/workspace/dataset/300WLPA_2d/{dir}/*.jpg')
        annot_paths = [p.replace('.jpg', '.json') for p in img_paths]
        perm = list(range(len(img_paths)))
        # random.shuffle(perm)
        img_paths = [img_paths[i] for i in perm]  # [:100000]
        annot_paths = [annot_paths[i] for i in perm]  # [:100000]

        for p, p_annot in zip(tqdm(img_paths), annot_paths):
            img = cv2.imread(p)
            with open(p_annot) as annot_file:
                annot = json.load(annot_file)
                landmarks = np.array(annot['landmarks'])
                angles = np.array(annot['angles'])

            new_img = draw_glasses(img.copy(), landmarks)
            new_p = p.replace(f'/300WLPA_2d/{dir}/', f'/300WLPA_glasses/{dir}/')
            new_p = new_p.replace("/home/tuanla/workspace/dataset", "/media/1T_SSD1/tuanla/dataset")
            # print(new_p)
            # util.show(new_img)

            os.makedirs(os.path.dirname(new_p), exist_ok=True)
            cv2.imwrite(new_p, new_img)

            json_dict = {
                "landmarks": landmarks.tolist(),
                "angles": angles.tolist()
            }
            json_string = json.dumps(json_dict)
            json_file = open(new_p.replace(".jpg", ".json"), "w")
            json_file.write(json_string)
        #     break
        # break
