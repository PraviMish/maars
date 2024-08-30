import glob
import os
import sys
import numpy as np
import pickle
import tqdm
import warnings

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import util.config as config
from numpy.core.fromnumeric import argsort
import lib.heart_volume.heart_utils as hu


def count():
    base_path = os.path.join(config.DATA_DIR, "LGE_Images")
    c = 0
    # Iterate through each patient
    for folder in sorted(glob.glob(os.path.join(base_path, "*/"))):
        dcm_file_names = os.listdir(folder)
        if len(dcm_file_names) == 0:
            c = c + 1
            continue
    return c


def lge2hvdict(write=False):
    # Establish base path
    base_path = os.path.join(config.DATA_DIR, "LGE_Images")

    # Check to see if we have a 'hv_dict_original' folder
    if not os.path.exists(config.hv_dict_path_original):
        os.mkdir(config.hv_dict_path_original)

    # Iterate through each patient
    for folder in tqdm.tqdm(sorted(glob.glob(os.path.join(base_path, "*/")))):
        for series in os.listdir(folder):
            if series.startswith("PSIR"):
                continue
            dcm_file_names = os.listdir(os.path.join(folder, series))
            if len(dcm_file_names) == 0:
                continue

            dcm_files = np.array(
                [os.path.join(folder, series, file) for file in dcm_file_names]
            )

            # Get patient name from the first dicom image
            pt_name = hu.read_dcm_file(dcm_files[0]).PatientName

            # Arbitrarily assume the first slice is the z-direction reference point
            ref_dcm = hu.read_dcm_file(dcm_files[0])
            sa_direction = hu._compute_sa_normal(ref_dcm)

            # Read the z locations and overall data for every dcm file in the dcm_files list
            dcm_data = [hu.read_dcm_file(dcm_files[i]) for i in range(len(dcm_files))]

            uids = []
            slice_locs = []
            for i in range(len(dcm_data)):
                dcm = dcm_data[i]
                uids.append(dcm.SeriesInstanceUID)
                pixel_array = dcm.pixel_array
                i_0 = pixel_array.shape[1] // 2
                j_0 = pixel_array.shape[0] // 2
                pixel_spacing = np.asarray(dcm.PixelSpacing)

                if "ImageOrientationPatient" in dcm and "ImagePositionPatient" in dcm:
                    slice_location = np.dot(
                        sa_direction,
                        hu.pixel_to_real_coordinates(
                            i_0,
                            j_0,
                            np.asarray(dcm.ImagePositionPatient),
                            np.asarray(dcm.ImageOrientationPatient),
                            pixel_spacing,
                        )[:-1],
                    )
                # elif "ImagePositionPatient" in dcm:
                #     # Assume that the SA direction is in the direction of increasing z
                #     this_pos = np.asarray(dcm.ImagePositionPatient)
                #     ref_pos = np.asarray(ref_dcm.ImagePositionPatient)
                #     slice_location = np.sign(this_pos[2] - ref_pos[2]) * np.linalg.norm(
                #         this_pos - ref_pos
                #     )
                else:
                    raise ValueError(
                        "Cannot find necessary tags to compute slice_location"
                    )

                slice_locs.append(slice_location)

            if len(set(uids)) > 1:
                warnings.warn(
                    "Multiple series in patient [{}] [{}]".format(pt_name, series)
                )
            for uid in set(uids):
                indexes = [i for i in range(len(uids)) if uids[i] == uid]
                if len(indexes) < 5:
                    warnings.warn(
                        "Too few frames ({}) in [{}] [{}] - Dropped".format(
                            len(indexes), pt_name, series
                        )
                    )
                    continue
                elif len(indexes) > 20:
                    warnings.warn(
                        "Too many frames ({}) in [{}] [{}] - Please double check".format(
                            len(indexes), pt_name, series
                        )
                    )
                    continue
                uid_dcm_files = dcm_files[indexes]
                uid_slice_locs = [slice_locs[i] for i in indexes]
                sorted_dcm_files = uid_dcm_files[argsort(uid_slice_locs)]

                unique_id = hu.generate_unique_id(config.hv_dict_path_original)
                hvdict = hu.dcm_to_hvdict(
                    unique_id,
                    sorted_dcm_files,
                    patient_name=str(pt_name),
                    mri_type="LGE",
                    segmentation_info=None,
                    seg_label_info=None,
                )
                # if hu.check_size_consistency(hvdict) is False:
                #     warnings.warn(
                #         "Inconsistant frame sizes: discarded patient [{}] series [{}]".format(
                #             pt_name, series
                #         )
                #     )
                #     continue
                if write:
                    file_name = os.path.join(
                        config.hv_dict_path_original,
                        "{}_{}_{}.pickle".format(str(pt_name), series, unique_id),
                    )
                    with open(file_name, "wb") as pickle_file:
                        pickle.dump(hvdict, pickle_file)

    return


if __name__ == "__main__":
    print(count())
    lge2hvdict(write=True)
