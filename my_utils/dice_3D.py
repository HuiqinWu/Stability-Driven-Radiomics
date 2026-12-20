import numpy as np

def dice_coefficient(image1, image2):
    """
    Calculate the Dice Coefficient between two 3D binary images.

    Parameters:
    image1 (numpy.ndarray): First 3D binary image (values should be 0 or 1).
    image2 (numpy.ndarray): Second 3D binary image (values should be 0 or 1).

    Returns:
    float: Dice Coefficient between image1 and image2.
    """

    # Ensure the input images are binary (0 or 1)
    image1 = np.asarray(image1).astype(bool)
    image2 = np.asarray(image2).astype(bool)

    # Calculate intersection and sums
    intersection = np.sum(image1 & image2)
    sum_images = np.sum(image1) + np.sum(image2)

    # Handle edge case to avoid division by zero
    if sum_images == 0:
        return 1.0 if intersection == 0 else 0.0

    # Calculate Dice Coefficient
    dice = 2.0 * intersection / sum_images

    return dice

# Example usage
if __name__ == "__main__":
    # Sample 3D binary images (e.g., could be masks or segmentations)
    image1 = np.random.randint(0, 2, size=(64, 64, 64))
    image2 = np.random.randint(0, 2, size=(64, 64, 64))

    dice = dice_coefficient(image1, image2)
    print(f"Dice Coefficient: {dice}")
