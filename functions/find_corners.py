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





def find_prominent_corners_image(image_path: str, max_corners: int = 4, quality_level: float = 0.02, min_distance: float = 20.0, k: float = 0.04,) -> np.ndarray:
    """
    Detect the strongest Harris corners in an image.

    Returns up to ``max_corners`` corner coordinates as an (N, 2) array of (x, y).
    """
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        useHarrisDetector=True,
        k=k,
    )

    if corners is None:
        return np.empty((0, 2), dtype=np.int32)

    return np.round(corners.reshape(-1, 2)).astype(np.int32)


def preview_blur_and_filter_image(
    image_path: str,
    filter_type: str = "gaussian",
    kernel_size: int = 5,
    sigma: float = 1.0,
    bilateral_d: int = 9,
    bilateral_sigma_color: float = 75.0,
    bilateral_sigma_space: float = 75.0,
    use_clahe: bool = False,
) -> np.ndarray:
    """
    Apply preprocessing and display original vs filtered image for debugging.

    filter_type options: "none", "gaussian", "median", "bilateral"

    Returns:
        The filtered grayscale image.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if kernel_size < 1:
        kernel_size = 1
    if kernel_size % 2 == 0:
        kernel_size += 1

    filter_key = filter_type.strip().lower()
    if filter_key == "none":
        filtered = gray.copy()
    elif filter_key == "gaussian":
        filtered = cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigmaX=sigma)
    elif filter_key == "median":
        filtered = cv2.medianBlur(gray, kernel_size)
    elif filter_key == "bilateral":
        filtered = cv2.bilateralFilter(
            gray,
            d=bilateral_d,
            sigmaColor=bilateral_sigma_color,
            sigmaSpace=bilateral_sigma_space,
        )
    else:
        raise ValueError(
            "Invalid filter_type. Use one of: 'none', 'gaussian', 'median', 'bilateral'."
        )

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        filtered = clahe.apply(filtered)

    import matplotlib.pyplot as plt

    original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(filtered, cmap="gray")
    axes[1].set_title(f"Filtered ({filter_key})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()

    return filtered





def order_corners(corners: np.ndarray) -> np.ndarray:
    """
    Orders corners as:
    top-left, top-right, bottom-right, bottom-left
    """
    corners = np.asarray(corners, dtype=np.float32)

    s = corners.sum(axis=1)
    diff = np.diff(corners, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = corners[np.argmin(s)]       # top-left
    ordered[2] = corners[np.argmax(s)]       # bottom-right
    ordered[1] = corners[np.argmin(diff)]    # top-right
    ordered[3] = corners[np.argmax(diff)]    # bottom-left

    return ordered.astype(np.int32)





def _corners_from_hough(edges: np.ndarray) -> np.ndarray:
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                            minLineLength=40, maxLineGap=20)
    if lines is None:
        return np.empty((0, 2), dtype=np.int32)

    segs = lines[:, 0, :].astype(np.float32)
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]

    keep = np.hypot(dx, dy) >= 30
    segs, dx, dy = segs[keep], dx[keep], dy[keep]
    if len(segs) < 4:
        return np.empty((0, 2), dtype=np.int32)

    angles = (np.arctan2(dy, dx) % np.pi).astype(np.float32)

    # Cluster into 2 dominant orientations using the doubled-angle trick so that
    # undirected lines differing by 180° map to the same point on the unit circle
    features = np.column_stack([np.cos(2 * angles), np.sin(2 * angles)]).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.01)
    _, labels, _ = cv2.kmeans(features, 2, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    labels = labels.flatten()

    rep_lines = []
    for gid in range(2):
        mask = labels == gid
        group_segs = segs[mask]
        group_angles = angles[mask]
        if len(group_segs) < 2:
            return np.empty((0, 2), dtype=np.int32)

        # Circular mean so angles straddling 0/π are averaged correctly
        mean_angle = np.arctan2(
            np.mean(np.sin(2 * group_angles)),
            np.mean(np.cos(2 * group_angles)),
        ) / 2
        if mean_angle < 0:
            mean_angle += np.pi

        # Project midpoints onto the perpendicular axis to split the two parallel sides
        mid_x = (group_segs[:, 0] + group_segs[:, 2]) / 2
        mid_y = (group_segs[:, 1] + group_segs[:, 3]) / 2
        perp = mean_angle + np.pi / 2
        proj = mid_x * np.cos(perp) + mid_y * np.sin(perp)
        median_proj = np.median(proj)

        for side_mask in [proj <= median_proj, proj > median_proj]:
            side = group_segs[side_mask]
            if len(side) == 0:
                return np.empty((0, 2), dtype=np.int32)
            pts = np.column_stack([
                np.concatenate([side[:, 0], side[:, 2]]),
                np.concatenate([side[:, 1], side[:, 3]]),
            ]).astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy, x0, y0 = float(vx), float(vy), float(x0), float(y0)
            # Line equation: -vy*x + vx*y + (vy*x0 - vx*y0) = 0
            rep_lines.append((-vy, vx, vy * x0 - vx * y0))

    if len(rep_lines) != 4:
        return np.empty((0, 2), dtype=np.int32)

    # Intersect each line from group 0 (indices 0,1) with each from group 1 (indices 2,3)
    corners = []
    for i in range(2):
        for j in range(2, 4):
            a1, b1, c1 = rep_lines[i]
            a2, b2, c2 = rep_lines[j]
            denom = a1 * b2 - a2 * b1
            if abs(denom) < 1e-6:
                continue
            corners.append([
                (b1 * c2 - b2 * c1) / denom,
                (a2 * c1 - a1 * c2) / denom,
            ])

    if len(corners) != 4:
        return np.empty((0, 2), dtype=np.int32)

    return order_corners(np.array(corners, dtype=np.float32))


def find_square_corners(image_path: str) -> np.ndarray:
    """
    Finds the outer corners of the most prominent square/rectangle-like object.

    Returns corners as an (N, 2) array of (x, y) where N <= 4, or empty array if not found.
    When exactly 4 corners are found they are ordered: top-left, top-right, bottom-right, bottom-left.

    Stage 1 applies a convex hull before polygon approximation so that a finger covering
    one corner (which creates a concavity) is smoothed over. If no valid candidate is found,
    Stage 2 falls back to Hough line detection and extends the square's visible edges to
    their intersections, recovering corners even when one is fully occluded.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Reduce noise but keep edges
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blur, 50, 150)

    # Close small gaps in the square outline
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1000:
            continue

        # Stage 1: convex hull fills the concavity caused by an occluding finger
        hull = cv2.convexHull(cnt)
        peri = cv2.arcLength(hull, True)

        for eps_factor in [0.01, 0.015, 0.02, 0.03, 0.04]:
            approx = cv2.approxPolyDP(hull, eps_factor * peri, True)

            if len(approx) <= 4 and cv2.isContourConvex(approx):
                corners = approx.reshape(-1, 2)
                candidates.append((area, corners))
                break

    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        corners = candidates[0][1]
        if len(corners) == 4:
            return order_corners(corners)
        return corners.astype(np.int32)

    # Stage 2: extend visible edge segments to their intersections
    return _corners_from_hough(edges)

