import numpy as np
from numpy.linalg import norm

def cost_ssd(patch1, patch2):
    """Compute the Sum of Squared Pixel Differences (SSD):

    Args:
        patch1: input patch 1 as (m, m) numpy array
        patch2: input patch 2 as (m, m) numpy array

    Returns:
        cost_ssd: the calcuated SSD cost as a floating point value
    """

    # START your code here
    # NOTE: You should remove the next line while coding
    
    # difference between patches
    difference = (patch1 - patch2)

    # square the differences ans sum them to get SSD
    cost_ssd = np.sum(difference**2)

    # END your code here

    assert np.isscalar(cost_ssd)
    return cost_ssd


def cost_nc(patch1, patch2):
    """Compute the normalized correlation cost (NC):

    Args:
        patch1: input patch 1 as (m, m) numpy array
        patch2: input patch 2 as (m, m) numpy array

    Returns:
        cost_nc: the calculated NC cost as a floating point value
    """

    # START your code here
    # HINT: You can use the norm() function imported from numpy.linalg
    # NOTE: You should remove the next line while coding
    
    # calculations for normalization
    l_diff = patch1 - np.mean(patch1)
    r_diff = patch2 - np.mean(patch2)

    # flatten the patches into 1D for the dot product calculation
    l_diff = l_diff.flatten()
    r_diff = r_diff.flatten()

    # calculating normalized correlation
    cost_nc = np.dot((l_diff / np.linalg.norm(l_diff)), 
                     (r_diff / np.linalg.norm(r_diff)))

    # END your code here

    assert np.isscalar(cost_nc)
    return cost_nc


def cost_function(patch1, patch2, alpha):
    """Compute the cost between two input window patches:
    Args:
        patch1: input patch 1 as (m, m) numpy array
        patch2: input patch 2 as (m, m) numpy array
        alpha: the weighting parameter for the cost function
    Returns:
        cost_val: the calculated cost value as a floating point value
    """
    assert patch1.shape == patch2.shape

    # START your code here
    # NOTE: You should remove the next line while coding
    
    # ssd cost is calculated
    ssd_cost = cost_ssd(patch1, patch2)
    # nc cost is calculated
    nc_cost = cost_nc(patch1, patch2)

    # weighted cost
    cost_val = alpha * ssd_cost + ((1 - alpha) * (1 - nc_cost))

    # END your code here

    assert np.isscalar(cost_val)
    return cost_val


def pad_image(input_img, window_size, padding_mode='symmetric'):
    """Output the padded image

    Args:
        input_img: an input image as a numpy array
        window_size: the window size as a scalar value, odd number
        padding_mode: the type of padding scheme, among 'symmetric', 'reflect', or 'constant'

    Returns:
        padded_img: padded image as a numpy array of the same type as image
    """
    assert np.isscalar(window_size)
    assert window_size % 2 == 1

    # START your code here
    # HINT: You can use the np.pad() function with mode=padding_mode
    # NOTE: You should remove the next line while coding

    # calculate padding width considering window_size
    pad_width = (window_size - 1) // 2
    # padding is applied with the mode chosen
    padded_img = np.pad(input_img, pad_width, mode=padding_mode)
    # END your code here

    return padded_img


def compute_disparity(padded_img_l, padded_img_r, max_disp, window_size, alpha):
    """Compute the disparity map by using the window-based matching:
    Args:
        padded_img_l: The padded left-view input image as 2-dimensional numpy array
        padded_img_r: The padded right-view input image as 2-dimensional numpy array
        max_disp: the maximum disparity as a search range
        window_size: the patch size for window-based matching, odd number
        alpha: the weighting parameter for the cost function
    Returns:
        disparity: numpy array (H,W) of the same size as the input image without padding
    """
    assert padded_img_l.ndim == 2 
    assert padded_img_r.ndim == 2 
    assert padded_img_l.shape == padded_img_r.shape
    assert max_disp > 0
    assert window_size % 2 == 1

    # START your code here
    # HINT: in numpy, there is a function named argmin
    # NOTE: You should remove the next line while coding

    # height and width of the padded image
    height_pi, width_pi = padded_img_l.shape
    # padding offset determined
    padding_size = window_size // 2

    # disparity map is initialized in a way that it will have 
    # the same size as the input images without padding
    disparity = np.zeros((height_pi - (2 * padding_size), width_pi - (2 * padding_size)))

    # loop through each pixel in the unpadded area
    for i in range(padding_size, height_pi - padding_size):
      for j in range(padding_size, width_pi - padding_size):

        # window patch in the left image
        l_patch = padded_img_l[i - padding_size : i + padding_size +  1,
                               j- padding_size : j + padding_size + 1]

        # initialize the list to store cost for disparities
        cost_list= []

        # loop over disparities within valid bounds
        for disp in range(min(max_disp, j - padding_size + 1)):

           # get the patch from the right image
           r_patch = padded_img_r[i - padding_size : i + padding_size + 1, 
                                  (j - disp) - padding_size : (j - disp) + padding_size + 1]
          
           # calculate cost
           cost = cost_function(l_patch, r_patch, alpha)

           # update the cost list by adding the current cost
           cost_list.append(cost)

        # retrieve the disparity with the lowest cost
        lc_disparity = np.argmin(cost_list)

        # update the disparity map
        disparity[i - padding_size, j - padding_size] = lc_disparity


    # END your code here

    assert disparity.ndim == 2
    return disparity


def compute_aepe(disparity_gt, disparity_res):
    """Compute the average end-point error of the estimated disparity map:

    Args:
        disparity_gt: the ground truth of disparity map as (H, W) numpy array
        disparity_res: the estimated disparity map as (H, W) numpy array

    Returns:
        aepe: the average end-point error as a floating point value
    """
    assert disparity_gt.ndim == 2 
    assert disparity_res.ndim == 2 
    assert disparity_gt.shape == disparity_res.shape

    # START your code here
    # NOTE: You should remove the next line while coding
    
    # absolute difference between ground truth and estimated disparity
    abs_diff = np.abs(disparity_gt - disparity_res)
    # average of the error across all pixels
    aepe = np.mean(abs_diff)

    # END your code here

    assert np.isscalar(aepe)
    return aepe


def optimal_alpha():
    """Return alpha that leads to the smallest EPE
    (w.r.t. other values)"""

    # TODO: You need to fix the alpha value
    # alpha = np.random.choice([-0.06, -0.01, 0.04, 0.1])

    # 0.1 is the alpha that gives the minimum AEPE
    alpha = 0.1
    return alpha
