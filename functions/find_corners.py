import cv2
import numpy as np


def find_corners_image(image_path: str, block_size: int = 2, ksize: int = 3, k: float = 0.04, threshold: float = 0.01) -> np.ndarray:
    """
    Detect Harris corners in an image.

    Returns an (N, 2) array of (x, y) corner coordinates.
    """
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = np.float32(gray)

    harris = cv2.cornerHarris(gray, blockSize=block_size, ksize=ksize, k=k)

    threshold_value = threshold * harris.max()
    corner_mask = harris > threshold_value
    ys, xs = np.where(corner_mask)

    return np.column_stack((xs, ys))


def _refine_corners_by_line_fit(contour: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """
    Fit a line through contour points along each polygon edge,
    then intersect adjacent fitted lines to find exact corner positions.
    """
    pts = contour.reshape(-1, 2).astype(np.float32)
    n = len(corners)
    fitted_lines = []

    for i in range(n):
        a = corners[i].astype(float)
        b = corners[(i + 1) % n].astype(float)
        edge = b - a
        edge_len = np.linalg.norm(edge)
        if edge_len < 1e-6:
            fitted_lines.append(None)
            continue

        edge_unit = edge / edge_len
        normal = np.array([-edge_unit[1], edge_unit[0]])
        rel = pts - a
        normal_dist = np.abs(rel @ normal)
        t = rel @ edge_unit
        mask = (normal_dist < 15) & (t > -edge_len * 0.1) & (t < edge_len * 1.1)
        edge_pts = pts[mask]

        if len(edge_pts) >= 2:
            line = cv2.fitLine(edge_pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
            fitted_lines.append(line.astype(float))
        else:
            fitted_lines.append(np.array([edge_unit[0], edge_unit[1], a[0], a[1]], dtype=float))

    refined = []
    for i in range(n):
        l1 = fitted_lines[(i - 1) % n]
        l2 = fitted_lines[i]
        if l1 is None or l2 is None:
            refined.append(corners[i].astype(float))
            continue
        vx1, vy1, x1, y1 = l1
        vx2, vy2, x2, y2 = l2
        denom = vx1 * vy2 - vy1 * vx2
        if abs(denom) < 1e-10:
            refined.append(corners[i].astype(float))
        else:
            t = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / denom
            refined.append(np.array([x1 + t * vx1, y1 + t * vy1]))

    return np.array(refined)


def find_paper_corners(image_path: str) -> np.ndarray | None:
    """
    Detect 3 or 4 corners of a white/light paper on various backgrounds.

    Uses Canny edge detection to find the largest quadrilateral contour,
    then refines corners by fitting lines through each edge and intersecting them.
    Returns an (N, 2) array of (x, y) corner coordinates, or None if not found.
    """
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    scale = min(1.0, 1000 / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)))

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    min_area = small.shape[0] * small.shape[1] * 0.1
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours[:5]:
        if cv2.contourArea(contour) < min_area:
            break
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) in (3, 4):
            corners = approx.reshape(-1, 2).astype(float)
            refined = _refine_corners_by_line_fit(contour, corners)
            return (refined / scale).astype(int)

    # Fallback: extreme hull points, no line refinement possible
    for contour in contours[:3]:
        if cv2.contourArea(contour) < min_area:
            continue
        hull = cv2.convexHull(contour).reshape(-1, 2)
        corners = [
            hull[np.argmin(hull[:, 0] + hull[:, 1])],
            hull[np.argmin(-hull[:, 0] + hull[:, 1])],
            hull[np.argmax(hull[:, 0] + hull[:, 1])],
            hull[np.argmax(-hull[:, 0] + hull[:, 1])],
        ]
        return (np.array(corners) / scale).astype(int)

    return None

