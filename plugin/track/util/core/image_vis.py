# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
import cv2
# from mmdet3d.core.bbox import points_cam2img
# Try alternative import paths for points_cam2img
try:
    from mmdet3d.core.bbox import points_cam2img
except ImportError:
    try:
        from mmdet3d.structures.bbox_3d import points_cam2img
    except ImportError:
        # Fallback implementation
        def points_cam2img(points, cam2img):
            """Convert points from camera coordinates to image coordinates."""
            points_2d = points @ cam2img.T
            points_2d[:, 2] = np.clip(points_2d[:, 2], a_min=1e-5, a_max=1e5)
            points_2d[:, 0] /= points_2d[:, 2]
            points_2d[:, 1] /= points_2d[:, 2]
            return points_2d[..., :2]


def draw_lidar_bbox3d_on_img(bboxes3d,
                            raw_img,
                            lidar2img_rt,
                            color=(0, 255, 0),
                            thickness=1):
    """Project the 3D bbox on 2D plane and draw on input image.

    Args:
        bboxes3d (numpy.array, shape=[M, 7]):
            3d bbox (x, y, z, x_size, y_size, z_size, yaw) to visualize.
        raw_img (numpy.array): The numpy array of image.
        lidar2img_rt (numpy.array, shape=[4, 4]): The projection matrix
            according to the camera intrinsic parameters.
        color (tuple[int]): The color of bbox. Default: (0, 255, 0).
        thickness (int, optional): The thickness of bbox. Default: 1.

    Returns:
        numpy.array: The image with bbox drawn.
    """
    img = raw_img.copy()
    corners_3d = bboxes3d.corners
    num_bbox = corners_3d.shape[0]
    pts_4d = np.concatenate([corners_3d.reshape(-1, 3),
                            np.ones((num_bbox * 8, 1))], axis=-1)
    pts_2d = pts_4d @ lidar2img_rt.T

    pts_2d[:, 2] = np.clip(pts_2d[:, 2], a_min=1e-5, a_max=1e5)
    pts_2d[:, 0] /= pts_2d[:, 2]
    pts_2d[:, 1] /= pts_2d[:, 2]
    imgfov_pts_2d = pts_2d[..., :2].reshape(num_bbox, 8, 2)

    return draw_corners_img(imgfov_pts_2d, img, color, thickness)


def draw_camera_bbox3d_on_img(bboxes3d,
                             raw_img,
                             cam2img,
                             color=(0, 255, 0),
                             thickness=1):
    """Project the 3D bbox on 2D plane and draw on input image.

    Args:
        bboxes3d (numpy.array, shape=[M, 7]):
            3d bbox (x, y, z, x_size, y_size, z_size, yaw) to visualize.
        raw_img (numpy.array): The numpy array of image.
        cam2img (numpy.array, shape=[4, 4]): The projection matrix
            according to the camera intrinsic parameters.
        color (tuple[int]): The color of bbox. Default: (0, 255, 0).
        thickness (int, optional): The thickness of bbox. Default: 1.

    Returns:
        numpy.array: The image with bbox drawn.
    """
    img = raw_img.copy()
    corners_3d = bboxes3d.corners
    num_bbox = corners_3d.shape[0]
    pts_4d = np.concatenate([corners_3d.reshape(-1, 3),
                            np.ones((num_bbox * 8, 1))], axis=-1)
    pts_2d = pts_4d @ cam2img.T

    pts_2d[:, 2] = np.clip(pts_2d[:, 2], a_min=1e-5, a_max=1e5)
    pts_2d[:, 0] /= pts_2d[:, 2]
    pts_2d[:, 1] /= pts_2d[:, 2]
    imgfov_pts_2d = pts_2d[..., :2].reshape(num_bbox, 8, 2)

    return draw_corners_img(imgfov_pts_2d, img, color, thickness)


def draw_depth_bbox3d_on_img(bboxes3d,
                            raw_img,
                            calib,
                            color=(0, 255, 0),
                            thickness=1):
    """Project the 3D bbox on 2D plane and draw on input image.

    Args:
        bboxes3d (numpy.array, shape=[M, 7]):
            3d bbox (x, y, z, x_size, y_size, z_size, yaw) to visualize.
        raw_img (numpy.array): The numpy array of image.
        calib (dict): Camera calibration information.
        color (tuple[int]): The color of bbox. Default: (0, 255, 0).
        thickness (int, optional): The thickness of bbox. Default: 1.

    Returns:
        numpy.array: The image with bbox drawn.
    """
    img = raw_img.copy()
    corners_3d = bboxes3d.corners
    num_bbox = corners_3d.shape[0]
    pts_4d = np.concatenate([corners_3d.reshape(-1, 3),
                            np.ones((num_bbox * 8, 1))], axis=-1)
    pts_2d = points_cam2img(pts_4d, calib['K'])

    imgfov_pts_2d = pts_2d.reshape(num_bbox, 8, 2)

    return draw_corners_img(imgfov_pts_2d, img, color, thickness)


def draw_corners_img(imgfov_pts_2d, img, color, thickness=1):
    """Draw the 3D bbox corners on image.

    Args:
        imgfov_pts_2d (numpy.array): The image plane coordinates of
            the 3D bbox corners. Shape: (N, 8, 2)
        img (numpy.array): The numpy array of image.
        color (tuple[int]): The color of bbox. Default: (0, 255, 0).
        thickness (int, optional): The thickness of bbox. Default: 1.

    Returns:
        numpy.array: The image with bbox drawn.
    """
    img = img.copy()
    num_bbox = imgfov_pts_2d.shape[0]

    for n in range(num_bbox):
        bbox = imgfov_pts_2d[n]  # 8, 2
        bbox = bbox.astype(np.int32)
        # Draw the edges
        for k in range(0, 4):
            i, j = k, (k + 1) % 4
            cv2.line(img, (bbox[i, 0], bbox[i, 1]), (bbox[j, 0], bbox[j, 1]),
                     color, thickness)

            i, j = k + 4, (k + 1) % 4 + 4
            cv2.line(img, (bbox[i, 0], bbox[i, 1]), (bbox[j, 0], bbox[j, 1]),
                     color, thickness)

            i, j = k, k + 4
            cv2.line(img, (bbox[i, 0], bbox[i, 1]), (bbox[j, 0], bbox[j, 1]),
                     color, thickness)

    return img 