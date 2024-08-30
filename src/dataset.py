from lib.datasets.heartdataset import HeartDataset


def get_mean_std(value_scale, dataset):
    assert dataset in ["hcm_hv_LGE_v4"]

    if dataset == "hcm_hv_LGE_v4":
        mean = [0.047]
        std = [0.903]

    mean = [x * value_scale for x in mean]
    std = [x * value_scale for x in std]

    return mean, std


def image_name_formatter(x):
    return f"image_{x:05d}.jpg"


def binarize_label(pos_labels, neg_labels, label):
    return 1 if label in pos_labels else 0 if label in neg_labels else -1


def get_training_data(
    image_path,
    annotation_path,
    table_path,
    dataset_name,
    input_type,
    block_input=[],
    spatial_transform=None,
    target_transform=None,
    normalize_table_data=False,
):
    assert dataset_name in ["HCM"]
    for i in input_type:
        assert i in [
            "gray",
            "graynmask",
            "table",
        ], "HCM image is only compatible with gray or graynmask input; HCM EHR is only compatible with table input"
    path_formatter = lambda root_path, image_id: root_path / f"{image_id}.pickle"

    if dataset_name == "HCM":
        training_data = HeartDataset(
            "training",
            annotation_path,
            table_path,
            normalize_table_data,
            image_path,
            hv_path_formatter=path_formatter,
            spatial_transform=spatial_transform,
            target_transform=target_transform,
            block_input=block_input,
            input_types=input_type,
        )
    else:
        raise ValueError("Dataset {} not supported.".format(dataset_name))

    return training_data


def get_validation_data(
    image_path,
    annotation_path,
    table_path,
    dataset_name,
    input_type,
    block_input=[],
    spatial_transform=None,
    target_transform=None,
    normalize_table_data=False,
):
    assert dataset_name in ["HCM"]
    for i in input_type:
        assert i in [
            "gray",
            "graynmask",
            "table",
        ], "HCM image is only compatible with gray or graynmask input; HCM EHR is only compatible with csv input"
    path_formatter = lambda root_path, image_id: root_path / f"{image_id}.pickle"

    if dataset_name == "HCM":
        validation_data = HeartDataset(
            "validation",
            annotation_path,
            table_path,
            normalize_table_data,
            image_path,
            hv_path_formatter=path_formatter,
            spatial_transform=spatial_transform,
            target_transform=target_transform,
            block_input=block_input,
            input_types=input_type,
        )
    else:
        raise ValueError("Dataset {} not supported.".format(dataset_name))

    return validation_data


def get_inference_data(
    image_path,
    annotation_path,
    table_path,
    dataset_name,
    input_type,
    inference_subset,
    block_input=[],
    spatial_transform=None,
    target_transform=None,
    normalize_table_data=False,
):
    assert dataset_name in ["HCM"]
    assert inference_subset in ["training", "validation", "testing", "all"]

    for i in input_type:
        assert i in [
            "gray",
            "graynmask",
            "table",
        ], "HCM image is only compatible with gray or graynmask input; HCM EHR is only compatible with csv input"
    path_formatter = lambda root_path, image_id: root_path / f"{image_id}.pickle"

    if dataset_name == "HCM":
        inference_data = HeartDataset(
            inference_subset,
            annotation_path,
            table_path,
            normalize_table_data,
            image_path,
            hv_path_formatter=path_formatter,
            spatial_transform=spatial_transform,
            target_transform=target_transform,
            block_input=block_input,
            input_types=input_type,
        )
    else:
        raise ValueError("Dataset {} not supported.".format(dataset_name))

    return inference_data
