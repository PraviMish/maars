import os
import glob
import pickle
import math
import sys
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import util.config as config
from lib.heart_volume import heart_classes as hc
import lib.heart_volume.heart_utils as hu
from skimage.filters import threshold_otsu
import tqdm
import tifffile
import json

const = {"lvbp": 1, "lvmyo": 4}


def get_margin(dimension_sum):
    front = np.min(np.argwhere(dimension_sum != 0))
    end = np.max(np.argwhere(dimension_sum != 0))

    return front, end


def get_limits(data_dir, percentile=100):
    """
    Get the limits of the heart volume in x, y, and z directions.
    """
    x_limits = []
    y_limits = []
    z_limits = []
    angles = []
    spacings = []
    z_slices = []
    for series in sorted(glob.glob(os.path.join(data_dir, "*.pickle"))):
        with open(series, "rb") as f:
            hv_dict = pickle.load(f)
        hv_obj = hc.HeartVolume(**hv_dict)
        xv, yv, zv = hv_obj.meshgrid
        x_limits.append(np.max(xv))
        y_limits.append(np.max(yv))
        z_limits.append(np.max(zv) - np.min(zv))
        z_slices.append(zv.shape[2])
        angles.append(hv_obj.rotation_angle)
        spacings.append(xv[0, 1, 0] - xv[0, 0, 0])

    x_limit = np.percentile(x_limits, percentile)
    y_limit = np.percentile(y_limits, percentile)
    z_limit = np.percentile(z_limits, percentile)
    spacing = max(set(spacings), key=spacings.count)
    z_slice = max(z_slices)

    return (x_limit, y_limit, z_limit), spacing, z_slice


def create_meshgrid(xyz_limits, xy_spacing, z_slices, boarder=20):
    xy_limits = max((xyz_limits[0], xyz_limits[1])) + boarder
    xy_half_pixels = math.ceil(xy_limits / xy_spacing - 0.5)
    xy_axis = (np.arange(-xy_half_pixels, xy_half_pixels) + 0.5) * xy_spacing
    z_spacing = xyz_limits[2] / (z_slices - 1)  # center around 0
    # z_axis = np.arange(z_slices) * z_spacing # start at 0
    z_axis = (
        np.arange(-math.ceil(z_slices / 2), math.ceil(z_slices / 2))
    ) * z_spacing  # center around 0

    meshgrid = np.meshgrid(xy_axis, xy_axis, z_axis)

    return meshgrid


def get_otsu_threshold(hv_obj):
    image = hv_obj.pixel_array
    seg = hv_obj.segmentation
    myo_intensities = image[seg == 4]
    thresh = threshold_otsu(myo_intensities)

    return thresh


def get_blood_pool_median(hv_obj):
    image = hv_obj.pixel_array
    seg = hv_obj.segmentation
    bp_intensities = image[seg == 1]
    bp_median = np.median(bp_intensities)
    return bp_median


def rescale_intensities_3d(hv_obj):
    # thresh = get_otsu_threshold(hv_obj)
    bp_median = get_blood_pool_median(hv_obj)
    if ~np.isnan(bp_median):
        image = hv_obj.pixel_array
        new_image = image / bp_median * 0.5
        hv_obj.pixel_array = new_image
    else:
        print("No blood pool segmentation: %s_%s" % (hv_obj.name, hv_obj.unique_id))


def rescale_intensities_2d(hv_obj):
    data_src = hv_obj.pixel_array
    data_msk = hv_obj.segmentation
    no_slices = data_src.shape[-1]
    # scale each slice by respective bloodpool. If bloodpool unavailabe, use closest one
    bp_medians = np.array([])
    for z in range(no_slices):
        bp_intensities = data_src[:, :, z][np.isclose(data_msk[:, :, z], const["lvbp"])]
        if np.sum(bp_intensities):
            bp_medians = np.append(bp_medians, np.median(bp_intensities))
        else:
            bp_medians = np.append(bp_medians, np.nan)

    # Linearly interpolate to get median bp intensity for slices with no bp
    nan_bp = np.isnan(bp_medians)
    bp_medians[nan_bp] = np.interp(
        np.where(nan_bp)[0],
        np.where(np.logical_not(nan_bp))[0],
        bp_medians[np.logical_not(nan_bp)],
    )

    if np.any(np.isclose(bp_medians, 0)):
        raise Exception("Blood pool median is zero.")

    # Divide by twice the median bp to make that region ~.5
    data_src_scaled = np.stack(
        [data_src[:, :, z] / (2 * bp_medians[z]) for z in range(no_slices)], axis=-1
    )

    # Zero out low intensities
    min_viable = np.percentile(data_src_scaled[np.isclose(data_msk, const["lvmyo"])], 1)
    data_src_scaled -= min_viable
    data_src_scaled = np.clip(data_src_scaled, 0, np.inf)
    data_src_scaled[
        np.logical_not(
            np.logical_or(
                np.isclose(data_msk, const["lvmyo"]),
                np.isclose(data_msk, const["lvbp"]),
            )
        )
    ] = 0

    hv_obj.pixel_array = data_src_scaled


def remove_zero_margin(image):
    x_margin = get_margin(image.sum(axis=1).sum(axis=1))
    y_margin = get_margin(image.sum(axis=0).sum(axis=1))
    image_no_margin = image[
        x_margin[0] : x_margin[1] + 1, y_margin[0] : y_margin[1] + 1, :
    ]

    return image_no_margin


def remove_zero_margin_hv(hv_obj):
    image = hv_obj.pixel_array
    mask = hv_obj.segmentation

    # if NaN in image, replace with 0
    if np.isnan(image).any():
        image[np.isnan(image)] = 0

    # remove zero margins
    x_margin = get_margin(image.sum(axis=1).sum(axis=1))
    y_margin = get_margin(image.sum(axis=0).sum(axis=1))
    z_margin = get_margin(image.sum(axis=0).sum(axis=0))

    image_no_margin = image[
        x_margin[0] : x_margin[1] + 1,
        y_margin[0] : y_margin[1] + 1,
        z_margin[0] : z_margin[1] + 1,
    ]
    if mask is not None:
        mask_no_margin = mask[
            x_margin[0] : x_margin[1] + 1,
            y_margin[0] : y_margin[1] + 1,
            z_margin[0] : z_margin[1] + 1,
        ]
    else:
        mask_no_margin = None

    # create new meshgrid for the new image
    x_axis = np.arange(image_no_margin.shape[0]) * hv_obj.children[0].pixel_spacing[0]
    x_axis = [x - (np.min(x_axis) + np.max(x_axis)) / 2 for x in x_axis]
    y_axis = np.arange(image_no_margin.shape[1]) * hv_obj.children[0].pixel_spacing[1]
    y_axis = [y - (np.min(y_axis) + np.max(y_axis)) / 2 for y in y_axis]
    z_axis = [z.slice_location for z in hv_obj.children[z_margin[0] : z_margin[1] + 1]]
    z_axis = [
        z - (np.min(z_axis) + np.max(z_axis)) / 2 for z in z_axis
    ]  # center around 0
    # z_axis = [z - np.min(z_axis) for z in z_axis] # start at 0

    new_meshgrid = np.meshgrid(y_axis, x_axis, z_axis)

    new_hv_obj = hc.HeartVolume(
        unique_id=hv_obj.unique_id,
        name=hv_obj.name,
        _pixel_array=image_no_margin,
        _segmentation=mask_no_margin,
        _meshgrid=new_meshgrid,
        _rotation_angle=hv_obj.rotation_angle,
    )

    return new_hv_obj


def preprocess_dataset(data_dir, save_dir):
    """
    Preprocess dataset by
    1) rescaling intensities
    2) removing zero margins
    3) interpolating to a universal meshgrid
    """
    temp_folder = os.path.join(save_dir, "temp")
    if not os.path.exists(temp_folder):
        os.mkdir(temp_folder)

    for hv_pickle in tqdm.tqdm(sorted(glob.glob(os.path.join(data_dir, "*.pickle")))):
        with open(hv_pickle, "rb") as f:
            hv_dict = pickle.load(f)
        hv_obj = hc.HeartVolume(**hv_dict)
        try:
            rescale_intensities_2d(hv_obj)

            new_hv_obj = remove_zero_margin_hv(hv_obj)
            hv_dict_temp = new_hv_obj.to_stored_dict()

            file_name = os.path.join(temp_folder, os.path.split(hv_pickle)[1])
            with open(file_name, "wb") as pickle_file:
                pickle.dump(hv_dict_temp, pickle_file)
        except:
            print("Error with " + hv_pickle)

    xyz_limits, xy_spacing, z_slice = get_limits(temp_folder)
    universal_meshgrid = create_meshgrid(xyz_limits, xy_spacing, z_slice)

    for hv_pickle in tqdm.tqdm(
        sorted(glob.glob(os.path.join(temp_folder, "*.pickle")))
    ):
        file_name = os.path.join(save_dir, os.path.split(hv_pickle)[1])
        if os.path.isfile(file_name):
            continue
        try:
            with open(hv_pickle, "rb") as f:
                hv_dict = pickle.load(f)
            hv_obj = hc.HeartVolume(**hv_dict)
            hv_obj.meshgrid = universal_meshgrid
            hv_dict_standard = hv_obj.to_stored_dict()

            with open(file_name, "wb") as pickle_file:
                pickle.dump(hv_dict_standard, pickle_file)
        except:
            print("Error with " + hv_pickle)


def preprocess_dataset_v2(data_dir, save_dir):
    """
    Preprocess dataset by
    1) removing zero margins
    2) interpolating to a universal meshgrid
    3) rescaling intensities
    """
    temp_folder = os.path.join(save_dir, "temp")
    if not os.path.exists(temp_folder):
        os.mkdir(temp_folder)
        for hv_pickle in tqdm.tqdm(
            sorted(glob.glob(os.path.join(data_dir, "*.pickle")))
        ):
            with open(hv_pickle, "rb") as f:
                hv_dict = pickle.load(f)
            hv_obj = hc.HeartVolume(**hv_dict)
            try:
                new_hv_obj = remove_zero_margin_hv(hv_obj)
                hv_dict_temp = new_hv_obj.to_stored_dict()

                file_name = os.path.join(temp_folder, os.path.split(hv_pickle)[1])
                with open(file_name, "wb") as pickle_file:
                    pickle.dump(hv_dict_temp, pickle_file)
            except:
                print("Error with " + hv_pickle)

    if os.path.exists(os.path.join(save_dir, "universal_meshgrid.npy")):
        universal_meshgrid = np.load(os.path.join(save_dir, "universal_meshgrid.npy"))
    else:
        xyz_limits, xy_spacing, z_slice = get_limits(temp_folder, percentile=95)
        # xy_spacing = xy_spacing*2
        universal_meshgrid = create_meshgrid(xyz_limits, xy_spacing, z_slice, boarder=0)
        np.save(os.path.join(save_dir, "universal_meshgrid.npy"), universal_meshgrid)

    for hv_pickle in tqdm.tqdm(
        sorted(glob.glob(os.path.join(temp_folder, "*.pickle")))
    ):
        try:
            file_name = os.path.join(save_dir, os.path.split(hv_pickle)[1])
            if os.path.isfile(file_name):
                continue
            with open(hv_pickle, "rb") as f:
                hv_dict = pickle.load(f)
            hv_obj = hc.HeartVolume(**hv_dict)
            hv_obj.meshgrid = universal_meshgrid, "image", "linear_then_mask"
            rescale_intensities_2d(hv_obj)
            hv_dict_standard = hv_obj.to_stored_dict()

            with open(file_name, "wb") as pickle_file:
                pickle.dump(hv_dict_standard, pickle_file)
        except Exception as e:
            print("Error with " + hv_pickle)
            print(e)


def hv_to_tiff(data_dir, save_dir, image):
    for hv_pickle in tqdm.tqdm(sorted(glob.glob(os.path.join(data_dir, "*.pickle")))):
        try:
            with open(hv_pickle, "rb") as f:
                hv_dict = pickle.load(f)
            hv_obj = hc.HeartVolume(**hv_dict)
            hv_obj = hu.pixel_array_for_visualization(hv_obj)
            img = hv_obj.pixel_array
            if image == "predicted" or image == "standard":
                seg = hv_obj.segmentation

            folder_name = os.path.join(
                save_dir, os.path.basename(hv_pickle).split(".")[0]
            )
            if not os.path.exists(folder_name):
                os.mkdir(folder_name)
            for slice in range(img.shape[2]):
                if image == "predicted" or image == "standard":
                    img_to_save = (img[:, :, slice] / hv_obj.pixel_array.max()).astype(
                        "float32"
                    )
                    bp_seg = (seg[:, :, slice] == 1).astype("float32")
                    myo_seg = (seg[:, :, slice] == 4).astype("float32")
                    tifffile.imwrite(
                        os.path.join(
                            folder_name, "{:0=2}_{}_image.tif".format(slice, image)
                        ),
                        img_to_save,
                        photometric="minisblack",
                    )
                    tifffile.imwrite(
                        os.path.join(
                            folder_name, "{:0=2}_{}_seg.tif".format(slice, image)
                        ),
                        np.concatenate(
                            [
                                [img_to_save * 0.3 + myo_seg * 0.7],
                                [img_to_save * 0.3],
                                [img_to_save * 0.3 + bp_seg * 0.7],
                            ],
                            axis=0,
                        ),
                        photometric="RGB",
                    )
                else:
                    tifffile.imwrite(
                        os.path.join(folder_name, "{:0=2}_{}.tif".format(slice, image)),
                        (img[:, :, slice] / hv_obj.pixel_array.max()).astype("float32"),
                        photometric="minisblack",
                    )

        except Exception as e:
            print("Error with {}".format(hv_pickle))
            print(e)


def hv_to_mha(data_dir, save_dir):
    for hv_pickle in tqdm.tqdm(sorted(glob.glob(os.path.join(data_dir, "*.pickle")))):
        try:
            save_path = os.path.join(
                save_dir, os.path.basename(hv_pickle).replace(".pickle", ".mha")
            )
            hu.hvdict_to_mha(hv_pickle, save_path)
        except:
            print("Error with {}".format(hv_pickle))


def get_mean_std(data_dir):
    """
    Get mean and std of dataset
    """
    means = []
    stds = []
    for hv_pickle in tqdm.tqdm(sorted(glob.glob(os.path.join(data_dir, "*.pickle")))):
        with open(hv_pickle, "rb") as f:
            hv_dict = pickle.load(f)
        hv_obj = hc.HeartVolume(**hv_dict)
        img = hv_obj.pixel_array
        mean = np.mean(img)
        std = np.std(img)

        means.append(mean)
        stds.append(std)

    dataset_mean = np.mean(means)
    dataset_std = np.sqrt(np.mean([std**2 for std in stds]))
    print("mean: {}, std: {}".format(dataset_mean, dataset_std))

    # write dict to file
    with open(os.path.join(data_dir, "mean_std.json"), "w") as f:
        json.dump({"mean": dataset_mean.item(), "std": dataset_std.item()}, f)


def get_mean_image(data_dir):
    """
    Get a mean image of dataset
    """

    n_images = 0
    universal_meshgrid = np.load(os.path.join(data_dir, "universal_meshgrid.npy"))
    image_size = universal_meshgrid.shape[1:]
    image_sum = np.zeros(image_size)
    for hv_pickle in tqdm.tqdm(sorted(glob.glob(os.path.join(data_dir, "*.pickle")))):
        with open(hv_pickle, "rb") as f:
            hv_dict = pickle.load(f)
        hv_obj = hc.HeartVolume(**hv_dict)
        img = hv_obj.pixel_array
        image_sum += img
        n_images += 1

    image_mean = image_sum / n_images

    mean_hv_obj = hc.HeartVolume(
        unique_id="P_Average",
        name="Average",
        _pixel_array=image_mean,
        _segmentation=None,
        _meshgrid=universal_meshgrid,
        _rotation_angle=0,
    )

    mean_hv_dict = mean_hv_obj.to_stored_dict()

    file_name = os.path.join(data_dir, "Average.pickle")
    with open(file_name, "wb") as pickle_file:
        pickle.dump(mean_hv_dict, pickle_file)


if __name__ == "__main__":
    data_dir = config.hv_dict_path_predicted
    data_save_dir = config.hv_dict_path_standard

    preprocess_dataset_v2(data_dir, data_save_dir)
    # get_mean_std(data_save_dir)
    # get_mean_image(data_save_dir)

    # tiff_save_dir = config.tiff_path_standard
    # hv_to_tiff(data_save_dir, tiff_save_dir, 'standard')
