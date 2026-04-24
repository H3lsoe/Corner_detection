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


def _intersect_hough_lines(rho1: float, theta1: float, rho2: float, theta2: float) -> np.ndarray | None:
    ct1, st1 = np.cos(theta1), np.sin(theta1)
    ct2, st2 = np.cos(theta2), np.sin(theta2)
    denom = ct1 * st2 - st1 * ct2
    if abs(denom) < 1e-10:
        return None
    x = (rho1 * st2 - rho2 * st1) / denom
    y = (rho2 * ct1 - rho1 * ct2) / denom
    return np.array([x, y])


def find_paper_corners(image_path: str) -> np.ndarray | None:
    """
    Detect 4 corners of a white/light paper on various backgrounds.

    Otsu thresholding segments the bright paper from the background, giving a
    clean mask free of internal texture (target rings, bullet holes, etc.).
    Hough lines on that mask boundary find the 4 paper edges and intersect them —
    so corners are computed even when physically obscured (e.g. a finger).
    Falls back to contour + per-edge line fitting if Hough cannot resolve 4 lines.

    Returns a (4, 2) array of (x, y) corner coordinates, or None if not found.
    """
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    scale = min(1.0, 1000 / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    sh, sw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu: automatically find brightness threshold separating paper from background
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Canny on the binary mask gives only the paper outline, no internal texture
    boundary = cv2.Canny(mask, 50, 150)

    # --- Primary: Hough lines on the clean paper boundary ---
    lines = cv2.HoughLines(boundary, 1, np.pi / 180, threshold=80)
    if lines is not None and len(lines) >= 4:
        rhos = lines[:, 0, 0]
        thetas = lines[:, 0, 1]

        # Split into 2 orientation groups at the largest angular gap
        idx = np.argsort(thetas)
        split = int(np.argmax(np.diff(thetas[idx]))) + 1
        g1, g2 = idx[:split], idx[split:]

        angle_diff = abs(np.median(thetas[g2]) - np.median(thetas[g1])) * 180 / np.pi
        if len(g1) >= 2 and len(g2) >= 2 and 45 < angle_diff < 135:
            def extreme_pair(group):
                r, t = rhos[group], thetas[group]
                return (r[np.argmin(r)], t[np.argmin(r)]), (r[np.argmax(r)], t[np.argmax(r)])

            corners = [
                _intersect_hough_lines(*l1, *l2)
                for l1 in extreme_pair(g1)
                for l2 in extreme_pair(g2)
            ]
            corners = [c for c in corners if c is not None]

            if len(corners) == 4:
                corners = np.array(corners)
                margin = max(sh, sw) * 0.3
                if (np.all(corners[:, 0] > -margin) and np.all(corners[:, 0] < sw + margin)
                        and np.all(corners[:, 1] > -margin) and np.all(corners[:, 1] < sh + margin)):
                    return (corners / scale).astype(int)

    # --- Fallback: contour from Otsu mask + per-edge line fitting ---
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    min_area = sh * sw * 0.1
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours[:5]:
        if cv2.contourArea(contour) < min_area:
            break
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) in (3, 4):
            refined = _refine_corners_by_line_fit(contour, approx.reshape(-1, 2).astype(float))
            return (refined / scale).astype(int)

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

