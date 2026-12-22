import cv2
import numpy as np

from keepid.camera import CameraMotion


def textured(seed=0, size=(480, 640)):
    noise = np.random.default_rng(seed).integers(0, 255, size, np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(noise, (0, 0), 3) * 3, cv2.COLOR_GRAY2BGR)


def shift(image, dx, dy):
    return cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), image.shape[1::-1],
                          borderMode=cv2.BORDER_REFLECT)


def test_finds_a_pan_and_reports_it_in_tracker_pixels():
    image = textured()
    motion = CameraMotion()
    motion.update(image, [], scale=2.0)
    A = motion.update(shift(image, 12, -5), [], scale=2.0)
    np.testing.assert_allclose(A[:, 2], [24, -10], atol=0.8)
    np.testing.assert_allclose(A[:, :2], np.eye(2), atol=0.01)


def test_moving_target_does_not_count_as_camera_motion():
    before = textured()
    after = before.copy()
    before[100:400, 100:400] = textured(1)[100:400, 100:400]
    after[100:400, 130:430] = textured(1)[100:400, 100:400]
    motion = CameraMotion()
    motion.update(before, [[95, 95, 435, 405]])
    np.testing.assert_allclose(motion.update(after, [])[:, 2], 0, atol=0.5)


def test_blank_frames_fall_back_to_no_motion():
    blank = np.zeros((480, 640, 3), np.uint8)
    motion = CameraMotion()
    motion.update(blank, [])
    np.testing.assert_allclose(motion.update(blank, []), [[1, 0, 0], [0, 1, 0]])
    assert motion.failures == 1
