import argparse
import json
from pathlib import Path
import pandas as pd


def annotation_csv_to_dict_for_images(annotation_path, hv_dir_path, split_index):
    database = {}

    data = pd.read_csv(annotation_path, header=0)
    keys = []
    subsets = []
    labels = []
    mri_ids = []
    for hv_file in hv_dir_path.iterdir():
        if hv_file.suffix == ".pickle":
            pickle_name = hv_file.name
            mri_id = int(pickle_name.split("_")[0])
            try:
                subset_index = data.loc[
                    data["MRI_ID"] == mri_id, "subset_{}".format(split_index)
                ].values[0]
                va = data.loc[data["MRI_ID"] == mri_id, "VA_Outcome"].values[0]
                if va:
                    label = "VA"
                else:
                    label = "Normal"

                if subset_index == 0:
                    subset = "testing"
                elif subset_index == 1:
                    subset = "training"
                elif subset_index == 2:
                    subset = "validation"

                keys.append(pickle_name.split(".")[0])
                mri_ids.append(mri_id)
                subsets.append(subset)
                labels.append(label)
            except:
                continue

    for i in range(len(keys)):
        key = keys[i]
        database[key] = {}
        database[key]["mri_id"] = mri_ids[i]
        database[key]["subset"] = subsets[i]
        database[key]["annotations"] = {"label": str(labels[i])}

    return database


def get_labels(csv_dir_path):
    labels = []
    for file_path in csv_dir_path.iterdir():
        labels.append("_".join(file_path.name.split("_")[:-2]))
    return sorted(list(set(labels)))


def annotation_csv_to_json_for_images(
    annotation_path, split_index, hv_dir_path, dst_json_path
):
    database = annotation_csv_to_dict_for_images(
        annotation_path, hv_dir_path, split_index
    )

    dst_data = {}
    dst_data["labels"] = ["Normal", "VA"]
    dst_data["database"] = {}
    dst_data["database"].update(database)

    with dst_json_path.open("w") as dst_file:
        json.dump(dst_data, dst_file)


def annotation_csv_to_dict(annotation_path, split_index):
    database = {}

    data = pd.read_csv(annotation_path, header=0)
    keys = []
    subsets = []
    labels = []
    mri_ids = []
    for i in range(len(data)):
        mri_id = data.loc[i, "MRI_ID"]
        subset_index = data.loc[i, "subset_{}".format(split_index)]
        va = data.loc[i, "VA_Outcome"]
        if va:
            label = "VA"
        else:
            label = "Normal"

        if subset_index == 0:
            subset = "testing"
        elif subset_index == 1:
            subset = "training"
        elif subset_index == 2:
            subset = "validation"

        keys.append(str(mri_id))
        mri_ids.append(int(mri_id))
        subsets.append(subset)
        labels.append(label)

    for i in range(len(keys)):
        key = keys[i]
        database[key] = {}
        database[key]["mri_id"] = mri_ids[i]
        database[key]["subset"] = subsets[i]
        database[key]["annotations"] = {"label": str(labels[i])}

    return database


def annotation_csv_to_json(annotation_path, split_index, dst_json_path):
    database = annotation_csv_to_dict(annotation_path, split_index)

    dst_data = {}
    dst_data["labels"] = ["Normal", "VA"]
    dst_data["database"] = {}
    dst_data["database"].update(database)

    with dst_json_path.open("w") as dst_file:
        json.dump(dst_data, dst_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "annotation_path",
        default=None,
        type=Path,
        help="Path of annotation file (csv)",
    )
    parser.add_argument(
        "hv_path",
        default=None,
        type=Path,
        help=("Path of heart volume files (pickle)"),
    )
    parser.add_argument(
        "dst_dir_path",
        default=None,
        type=Path,
        help="Directory path of destination json files",
    )

    argv = [
        "D:/datasets/HCM_DATA/HCM_EHR/HCM_VAv2_Outcomes_5foldCV.csv",
        "D:/datasets/HCM_DATA/hv_dict_standard_LGE_originalMAG_v2/",
        "D:/datasets/HCM_DATA/data_splits",
    ]
    args = parser.parse_args(argv)

    for split_index in range(5):
        # Annotation for images
        dst_json_path_image = args.dst_dir_path / "HCM_Kfold{}_image.json".format(
            split_index
        )
        annotation_csv_to_json_for_images(
            args.annotation_path, split_index, args.hv_path, dst_json_path_image
        )

        # Annotation for EHR (patient-level)
        dst_json_path_ehr = args.dst_dir_path / "HCM_Kfold_{}_ehr.json".format(
            split_index
        )
        annotation_csv_to_json(args.annotation_path, split_index, dst_json_path_ehr)
