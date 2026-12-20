import numpy as np

def intersection_over_union(image1, image2):
    """
    Calculate the Intersection over Union (IoU) between two 3D binary images.

    Parameters:
    image1 (numpy.ndarray): First 3D binary image (values should be 0 or 1).
    image2 (numpy.ndarray): Second 3D binary image (values should be 0 or 1).

    Returns:
    float: IoU between image1 and image2.
    """

    # Ensure the input images are binary (0 or 1)
    image1 = np.asarray(image1).astype(bool)
    image2 = np.asarray(image2).astype(bool)

    # Calculate intersection and union
    intersection = np.sum(image1 & image2)
    union = np.sum(image1 | image2)

    # Handle edge case to avoid division by zero
    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    # Calculate IoU
    iou = intersection / union

    return iou

# Example usage
if __name__ == "__main__":
    # Sample 3D binary images (e.g., could be masks or segmentations)
    image1 = np.random.randint(0, 2, size=(64, 64, 64))
    image2 = np.random.randint(0, 2, size=(64, 64, 64))

    iou = intersection_over_union(image1, image2)
    print(f"Intersection over Union (IoU): {iou}")
