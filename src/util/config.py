# Definitions to be used in this HCM_Project folder
import os

# Main directory of the project
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Directory where all data is stored
DATA_DIR = "d:/datasets/HCM_DATA"

# Directory where original hv_dict are stored
hv_dict_path_original = os.path.join(DATA_DIR, "hv_dict_original_LGE")
tiff_path_original = os.path.join(DATA_DIR, "tiff_original_LGE")

# Directory where predicted hv_dict are stored
hv_dict_path_predicted = os.path.join(DATA_DIR, "hv_dict_predicted_LGE")
tiff_path_predicted = os.path.join(DATA_DIR, "tiff_predicted_LGE")

# Directory where standardized hv_dict are stored
hv_dict_path_standard = os.path.join(DATA_DIR, "hv_dict_standard_LGE")
tiff_path_standard = os.path.join(DATA_DIR, "tiff_standard_LGE")
