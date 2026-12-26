"""Shared single-face tracking and CNVSRC mouth alignment."""
import cv2
import numpy as np

from runtime.paths import MODELS


def template():
    return np.load(MODELS / "cnv/preparation/20words_mean_face.npy")[[28, 33, 36, 39, 42, 45, 48, 54]]


FPS = 25


def crop(frame, tracker, reference):
    result = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not result.multi_face_landmarks or len(result.multi_face_landmarks) != 1:
        return None
    points = result.multi_face_landmarks[0].landmark
    size = np.array(frame.shape[1::-1])
    # Correspondences to the eight stable 68-point landmarks in CNVSRC.
    observed = np.float32([[points[i].x, points[i].y]
                           for i in (6, 2, 33, 133, 362, 263, 61, 291)]) * size
    if np.linalg.norm(observed[2] - observed[5]) < 16:
        return None
    matrix, _ = cv2.estimateAffinePartial2D(observed, reference, method=cv2.LMEDS)
    if matrix is None:
        return None
    mouth = observed[-2:].mean(axis=0)
    matrix[:, 2] += 43.5 - (matrix[:, :2] @ mouth + matrix[:, 2])
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    upper, lower = (np.array([points[i].x, points[i].y]) * size for i in (13, 14))
    aperture = np.linalg.norm(upper - lower) / max(1, np.linalg.norm(observed[-2] - observed[-1]))
    patch = cv2.warpAffine(gray, matrix, (88, 88))
    # Reject off-screen mouths and uniformly covered patches even if tracking persists.
    if (np.any(mouth < 0) or np.any(mouth >= size)
            or patch[32:56, 24:64].std() < 3):
        return None
    return patch, aperture
