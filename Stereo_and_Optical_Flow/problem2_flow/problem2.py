from types import MethodDescriptorType
import numpy as np
from scipy import interpolate
from scipy.signal import convolve2d
from functools import partial
conv2d = partial(convolve2d, mode="same", boundary="symm")
from scipy import signal

def compute_derivatives(im1, im2):
    """Compute dx, dy and dt derivatives.

    Args:
        im1: first image
        im2: second image

    Returns:
        Ix, Iy, It: derivatives of im1 w.r.t. x, y and t
    """
    assert im1.shape == im2.shape

    # START your code here
    # HINT: You can use the conv2d defined in Line 5 for convolution operations
    # NOTE: You should remove the next three lines while coding

    # computing derivatives with central difference kernels (slide 21 of lecture 15)
    cdiff_x = np.array([[-1, 0, 1]])
    cdiff_y = np.array([[-1], [0], [1]])

    # (t+1) - t  temporal difference will give us It
    It = im2 - im1

    # computing the derivatives using conv2d
    Ix = conv2d(im1, cdiff_x)
    Iy = conv2d(im1, cdiff_y)
    
    # END your code here

    assert Ix.shape == im1.shape and \
           Iy.shape == im1.shape and \
           It.shape == im1.shape

    return Ix, Iy, It


## THIS IS MY CODE FROM ASSIGNMENT 1

# returns a 1D Gaussian filter for a given value of sigma
def gauss1d(sigma):
  ceil = np.ceil(sigma * 6)
  # computing length of filter
  length = ceil if ceil % 2 == 1 else ceil + 1
  # generating a 1D array of x values
  x_array = np.arange(-(length - 1) / 2, ((length - 1) / 2) + 1)
  # passing the 1D array through the given density function
  result = np.array(list(map(lambda x: np.exp(-x**2 / (2 * sigma**2)), x_array)))
  # normalization
  final_result = result / np.sum(result)
  return final_result

# returns a 2D Gaussian filter for a given value of sigma
def gauss2d(sigma):
  # creating 1D Gaussian filter
  arr1 = gauss1d(sigma)
  arr1 = arr1[np.newaxis]
  arr2 = np.transpose(arr1)
  # convolution of a 1D Gaussian with its transpose
  result_2d = signal.convolve2d(arr1, arr2)
  return result_2d

### END OF CODE FROM ASSIGNMENT 1

def compute_motion(Ix, Iy, It, patch_size=15, aggregate="const", sigma=2.2):
    """Computes one iteration of optical flow estimation.

    Args:
        Ix, Iy, It: image derivatives w.r.t. x, y and t
        patch_size: specifies the side of the square region R in Eq. (1)
        aggregate: indicates whether to use Gaussian weighting
        sigma: if aggregate=='gaussian', use this sigma for the Gaussian kernel
    Returns:
        u: optical flow in x direction
        v: optical flow in y direction

    All outputs have the same dimensionality as the input
    """
    assert Ix.shape == Iy.shape and \
            Iy.shape == It.shape

    # START your code here
    # HINT: You can use the conv2d defined in Line 5 for convolution operations
    # NOTE: You can use either linear algebra knowledge or numpy.linalg.inv() for the matrix inverse
    # NOTE: You should remove the next two lines while coding

    # initialize u and v (flow vectors) with the same shape as Ix ans Iy
    u = np.zeros_like(Ix)
    v = np.zeros_like(Iy)

    # calculating half of the patch so we can exclude the boundary pixels in the loop
    half_size = patch_size // 2

    # height and width of image
    height, width = Ix.shape

    # loop through each pixel
    for y in range(half_size, (height - half_size)):
      for x in range(half_size, (width - half_size)):

        # specify the current patch 
        x_patch = Ix[ (y - half_size) : (y + half_size +1),
                      (x - half_size) : (x + half_size +1)]
        y_patch = Iy[ (y - half_size) : (y + half_size +1),
                      (x - half_size) : (x + half_size +1)]
        t_patch = It[ (y - half_size) : (y + half_size +1),
                      (x - half_size) : (x + half_size +1)]

        # use gaussian kernel if aggregate == "gaussian"
        if aggregate ==  "gaussian":
          kernel = gauss2d(sigma)
        # otherwise use a uniform kernel
        else:
          kernel = np.ones((patch_size, patch_size))


        # compute the elements of A^TA
        sumIx2 = np.sum(kernel * (x_patch ** 2))
        sumIxIy = np.sum(kernel * (x_patch * y_patch))
        sumIy2 = np.sum(kernel * (y_patch ** 2))

        # A^TA
        ATA = np.array([[sumIx2, sumIxIy], [sumIxIy, sumIy2]])

        # compute the elements of A^T b
        ATb1 = - np.sum(kernel * (x_patch * t_patch))
        ATb2 = - np.sum(kernel *(y_patch * t_patch))

        # construct (A^T b)
        ATb = np.array([ATb1, ATb2])

        # solving for v = = (A^TA)^-1 A^T b
        # if ATA is invertible
        if np.linalg.det(ATA) != 0:
          ATA_inv = np.linalg.inv(ATA)
          flow = ATA_inv.dot(ATb)
          u[y,x] = flow[0]
          v[y,x] = flow[1]


    # END your code here

    assert u.shape == Ix.shape and \
            v.shape == Ix.shape
    return u, v



def warp(im, u, v):
    """Warping of a given image using provided optical flow.

    Args:
        im: input image
        u, v: optical flow in x and y direction

    Returns:
        im_warp: warped image (of the same size as input image)
    """
    assert im.shape == u.shape and \
            u.shape == v.shape

    # START your code here
    # HINT: You can use the np.meshgrid() function
    # HINT: You can use the interpolate.griddata() function with method='linear' and fill_value=0
    # NOTE: You should remove the next line while coding

    # height and width of the image
    im_height, im_width = im.shape

    # using np.meshgrid to create coordinate grid 
    pixel_y, pixel_x = np.meshgrid(np.arange(im_height), np.arange(im_width), indexing= 'ij')

    # original coordinates
    og_coords = np.vstack((pixel_x.flatten(), pixel_y.flatten())).T

    # adding optical flow to grid to get the new positions each pixel moved to
    x_pos = pixel_x + u
    y_pos = pixel_y + v

    # make sure coordinates are within the image bounds
    x_pos = np.clip(x_pos, 0, im_width - 1)
    y_pos = np.clip(y_pos, 0, im_height - 1)

    # stack the new coordinates for interpolation
    warped_coords = np.vstack((x_pos.flatten(), y_pos.flatten())).T

    # interpolate the original image and produce warped image
    im_warp = interpolate.griddata(warped_coords, im.flatten(), og_coords, 
              method = 'linear', fill_value=0)

    im_warp = im_warp.reshape(im.shape)

    # END your code here

    assert im_warp.shape == im.shape
    return im_warp



def compute_cost(im1, im2):
    """Implementation of the cost minimised by Lucas-Kanade."""
    assert im1.shape == im2.shape

    # START your code here
    # NOTE: You should remove the next line while coding

    # calculate the SSD between the warped image 1 and image 2
    ssd = np.sum((im1 - im2) ** 2)

    # number of pixels
    pixel_num = im1.shape[0] * im1.shape[1]

    # divide the SSD value by the number of pixels
    d = ssd / pixel_num
    # END your code here

    assert isinstance(d, float)
    return d




