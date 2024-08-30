import glob
import os
import sys
import shutil
import pandas as pd
import numpy as np
from characterize_data import inspect_series

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import util.config as config


def create_data_catalog(data_dir, catalog_path):
    """
    Create data catalog for the whole raw DICOM dataset
    """
    catalog = inspect_series(
        data_dir,
        ["0010|0010", "0020|0011", "0008|103e"],
        ["Patient Name", "Series Number", "Series Description"],
    )
    catalog.to_excel(catalog_path)


def make_LGE_folders():
    path = os.path.join(config.DATA_DIR, "LGE_Images")
    table = pd.read_csv(os.path.join(config.DATA_DIR, "SAX_LGE_Image_Names.csv"))
    for i in range(table.shape[0]):
        pt_info = table.iloc[i]
        id = str(pt_info["MRI_ID"])
        pt_folder = os.path.join(path, id)
        if not os.path.isdir(pt_folder):
            os.mkdir(pt_folder)
        if len(pt_info.dropna()) == 2:
            continue
        folders = pt_info.drop(["MRI_ID", "SAX LGE"])
        folder_names = [key for key in folders.keys()]
        for name in folder_names:
            if not os.path.isdir(os.path.join(pt_folder, name)):
                os.mkdir(os.path.join(pt_folder, name))


def sort_LGE(execute=False):
    data_path = os.path.join(config.DATA_DIR, "DicomImages")
    dest_path = os.path.join(config.DATA_DIR, "LGE_Images")
    LGE_table = pd.read_csv(os.path.join(config.DATA_DIR, "SAX_LGE_Image_Names.csv"))
    for i in range(LGE_table.shape[0]):
        patient_info = LGE_table.iloc[i]
        pt_ID = str(patient_info["MRI_ID"])
        if len(patient_info.dropna()) == 2:
            continue
        pt_path = glob.glob(os.path.join(data_path, pt_ID, "*/"))[0]
        all_folders = np.array(os.listdir(pt_path))
        print(pt_path)
        series_num = np.array(
            [
                (all_folders[i].split(" ")[0].replace("[", "").replace("]", ""))
                for i in range(len(all_folders))
            ]
        )
        LGE_series = patient_info.dropna().drop(["MRI_ID", "SAX LGE"])
        folder_names = [key for key in LGE_series.keys()]
        for name in folder_names:
            series = str(int(LGE_series[name]))
            folders = all_folders[series == series_num]
            for folder in sorted(folders):
                dcm_file_names = os.listdir(os.path.join(pt_path, folder))
                dcm_files = [
                    os.path.join(pt_path, folder, file) for file in dcm_file_names
                ]
                if execute == True:
                    for file in dcm_files:
                        shutil.move(file, os.path.join(dest_path, pt_ID, name))


def make_cine_folders():
    path = os.path.join(config.DATA_DIR, "Cine_Images")
    table = pd.read_csv(os.path.join(config.DATA_DIR, "SAX_Cine_Image_Names.csv"))
    for i in range(table.shape[0]):
        id = str(table["MRI_ID"].iloc[i])
        if not os.path.isdir(os.path.join(path, id)):
            os.mkdir(os.path.join(path, id))


def sort_cine(execute=False):
    data_path = os.path.join(config.DATA_DIR, "DicomImages")
    dest_path = os.path.join(config.DATA_DIR, "Cine_Images")
    cine_table = pd.read_csv(os.path.join(config.ROOT_DIR, "SAX_Cine_Image_Names.csv"))
    for i in range(cine_table.shape[0]):
        patient_info = cine_table.iloc[i]
        pt_ID = str(patient_info["MRI_ID"])
        img_file_name = patient_info["Image"]
        if img_file_name == "None" or img_file_name == "Special":
            continue
        pt_path = glob.glob(os.path.join(data_path, pt_ID, "*/"))[0]
        image_path = os.path.join(pt_path, img_file_name)
        dcm_file_names = os.listdir(image_path)
        dcm_files = [os.path.join(image_path, file) for file in dcm_file_names]
        if execute == True:
            new_folder = os.path.join(dest_path, pt_ID)
            if len(os.listdir(new_folder)) == 0:
                for file in dcm_files:
                    shutil.move(file, new_folder)


def delete_folders(execute=False):
    path = os.path.join(config.DATA_DIR, "DicomImages")
    LGE_table = pd.read_csv(os.path.join(config.DATA_DIR, "SAX_LGE_Image_Names.csv"))
    cine_table = pd.read_csv(os.path.join(config.DATA_DIR, "SAX_Cine_Image_Names.csv"))
    count = 0
    for i in range(LGE_table.shape[0]):
        lge_info = LGE_table.iloc[i]
        id = lge_info["MRI_ID"]
        cine_info = cine_table[cine_table["MRI_ID"] == id]
        cine_name = cine_info["Image"].values[0]
        if cine_name != "None" and cine_name != "Special":
            if len(lge_info.dropna()) > 2:
                pt_to_delete = os.path.join(path, str(id))
                count = count + 1
                if execute == True:
                    if os.path.isdir(pt_to_delete):
                        shutil.rmtree(pt_to_delete)
    print(count)


if __name__ == "__main__":
    make_LGE_folders()
    sort_LGE(execute=True)
    create_data_catalog(
        os.path.join(config.DATA_DIR, "LGE_Images"),
        os.path.join(config.DATA_DIR, "LGE_Images", "lge_data_catalog.xlsx"),
    )
    make_cine_folders()
    sort_cine(execute=False)
    create_data_catalog(
        os.path.join(config.DATA_DIR, "Cine_Images"),
        os.path.join(config.DATA_DIR, "LGE_Images", "cine_data_catalog.csv"),
    )
    delete_folders(execute=False)
