import numpy as np
from scipy.spatial.distance import directed_hausdorff

"""
Non-zero Coordinates: 
The function first extracts the coordinates of all non-zero points in each image using np.nonzero(image). 
This gives us the points that represent the shape in the binary images.


Directed Hausdorff Distance: 
The function computes the directed Hausdorff distance from image1 to image2 and from image2 to image1. 
The directed Hausdorff distance from set A to set B is the maximum distance from a point in A to its closest point in B.


Final Hausdorff Distance: 
The final Hausdorff distance is the maximum of the two directed distances.
"""

def hausdorff_distance(image1, image2):
    """
    Calculate the Hausdorff Distance between two 3D binary images.

    Parameters:
    image1 (numpy.ndarray): First 3D binary image (values should be 0 or 1).
    image2 (numpy.ndarray): Second 3D binary image (values should be 0 or 1).

    Returns:
    float: Hausdorff Distance between image1 and image2.
    """

    # Extract the coordinates of the non-zero points in the images
    points_image1 = np.array(np.nonzero(image1)).T
    points_image2 = np.array(np.nonzero(image2)).T

    # Calculate the directed Hausdorff distances
    forward_hausdorff = directed_hausdorff(points_image1, points_image2)[0]
    backward_hausdorff = directed_hausdorff(points_image2, points_image1)[0]

    # The Hausdorff distance is the maximum of the directed Hausdorff distances
    hausdorff_dist = max(forward_hausdorff, backward_hausdorff)
    hausdorff_95 = np.percentile(hausdorff_dist, 95)

    return hausdorff_95

# Example usage
if __name__ == "__main__":
    # Sample 3D binary images (e.g., could be masks or segmentations)
    image1 = np.random.randint(0, 2, size=(64, 64, 64))
    image2 = np.random.randint(0, 2, size=(64, 64, 64))

    hausdorff_dist = hausdorff_distance(image1, image2)
    print(f"Hausdorff Distance: {hausdorff_dist}")
