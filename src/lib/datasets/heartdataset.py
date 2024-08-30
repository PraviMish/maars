import imp
import json
import time
from pathlib import Path

import torch
import torch.utils.data as data

import numpy as np
import pandas as pd

from .loader import HeartVolumeLoader


def get_class_labels(data):
    class_labels_map = {}
    index = 0
    for class_label in data['labels']:
        class_labels_map[class_label] = index
        index += 1
    return class_labels_map


def get_database(data, subset, image_root_path, path_formatter):
    image_ids = []
    mri_ids = []
    image_paths = []
    annotations = []

    for key, value in data['database'].items():
        this_subset = value['subset']
        if this_subset == subset or subset == 'all':
            image_ids.append(key)
            mri_ids.append(value['mri_id'])
            annotations.append(value['annotations'])
            if 'video_path' in value:
                image_paths.append(Path(value['video_path']))
            else:
                image_paths.append(path_formatter(image_root_path, key))

    return image_ids, mri_ids, image_paths, annotations


class HeartDataset(data.Dataset):

    def __init__(self,
                 subset,
                 annotation_path,
                 table_path=None,
                 normalize_table_data=False,
                 image_root_path=None,
                 hv_loader=None,
                 hv_path_formatter=(lambda image_path, image_id: image_path / image_id),
                 spatial_transform=None,
                 target_transform=None,
                 block_input=[],
                 input_types=['gray'],
                 target_type='label'
                 ):
        
        self.input_types = input_types
        self.block_input = block_input

        if 'gray' in input_types or 'graynmask' in input_types:
            self.data, self.class_names, self.class_sample_num = self.__make_dataset_for_hv(
                image_root_path, annotation_path, subset, hv_path_formatter)
            self.mean_image = image_root_path / 'Average_JH.pickle'
        else:
            self.data, self.class_names, self.class_sample_num = self.__make_dataset(
                annotation_path, subset)
        
        if 'table' in input_types:
            self.normalize_table_data = normalize_table_data
            self.mri_ids = []
            self.covariates = []
            self.covariates_mean = []
            self.covariates_std = []
            for t in table_path:
                table = pd.read_csv(t)
                mri_ids = table['MRI_ID']
                covariates = table.drop(['MRI_ID'], axis=1).astype(float)
                covariates_mean = torch.tensor(covariates.loc[mri_ids=='mean'].values).view(-1,).float()
                covariates_std = torch.tensor(covariates.loc[mri_ids=='std'].values).view(-1,).float()
                self.mri_ids.append(mri_ids.iloc[0:-2])
                covariates = covariates.iloc[0:-2]
                self.covariates.append(covariates)
                self.covariates_mean.append(covariates_mean)
                self.covariates_std.append(covariates_std)

        self.spatial_transform = spatial_transform
        self.target_transform = target_transform

        if hv_loader is None:
            self.loader = HeartVolumeLoader()
        else:
            self.loader = hv_loader

        self.target_type = target_type
        # self.data_timer = {"loading_time": 0, "rotation_time": 0, "transform_time": 0, "total_time": 0}

    def __make_dataset(self, annotation_path, subset):
        with annotation_path.open('r') as f:
            data = json.load(f)
        
        mri_ids = []
        annotations = []
        for _, value in data['database'].items():
            this_subset = value['subset']
            if this_subset == subset or subset == 'all':
                mri_ids.append(value['mri_id'])
                annotations.append(value['annotations'])

        class_to_idx = get_class_labels(data)
        idx_to_class = {}
        class_sample_num = {}
        for name, label in class_to_idx.items():
            idx_to_class[label] = name
            class_sample_num[label] = 0

        n_samples = len(mri_ids)
        dataset = []
        for i in range(n_samples):
            if i % (n_samples // 5) == 0:
                print('dataset loading [{}/{}]'.format(i, n_samples))

            if 'label' in annotations[i]:
                label = annotations[i]['label']
                label_id = class_to_idx[label]
            else:
                label = 'test'
                label_id = -1

            sample = {
                'mri_id': mri_ids[i],
                'label': label_id
            }
            dataset.append(sample)
            class_sample_num[label_id] += 1

        return dataset, idx_to_class, class_sample_num
    
    def __make_dataset_for_hv(self, image_root_path, annotation_path, subset, hv_path_formatter):
        with annotation_path.open('r') as f:
            data = json.load(f)
        image_ids, mri_ids, image_paths, annotations = get_database(
            data, subset, image_root_path, hv_path_formatter)
        class_to_idx = get_class_labels(data)
        idx_to_class = {}
        class_sample_num = {}
        for name, label in class_to_idx.items():
            idx_to_class[label] = name
            class_sample_num[label] = 0

        n_images = len(image_ids)
        dataset = []
        for i in range(n_images):
            if i % (n_images // 5) == 0:
                print('dataset loading [{}/{}]'.format(i, len(image_ids)))

            if 'label' in annotations[i]:
                label = annotations[i]['label']
                label_id = class_to_idx[label]
            else:
                label = 'test'
                label_id = -1

            image_path = image_paths[i]
            if not image_path.exists():
                continue

            sample = {
                'image': image_path,
                'image_ids_id': image_ids[i],
                'mri_id': mri_ids[i],
                'label': label_id
            }
            dataset.append(sample)
            class_sample_num[label_id] += 1

        return dataset, idx_to_class, class_sample_num    

    def __loading_hv(self, path, image_format):
        # start_time = time.time()
        hv = self.loader(path)
        # loading_end_time = time.time()
        hv_img = hv.pixel_array
        hv_img = np.rot90(hv_img.copy(), -round(hv.rotation_angle/90))
        # rotation_end_time = time.time()
        if hv.segmentation is not None:
            hv_seg = hv.segmentation/4
            hv_seg = np.rot90(hv_seg.copy(), -round(hv.rotation_angle/90))

        if self.spatial_transform is not None:
            self.spatial_transform.randomize_parameters()
            slices = [self.spatial_transform(np.clip(hv_img[:,:,slice,None],0,1)) for slice in range(hv_img.shape[2])]
            if hv.segmentation is not None:
                segs = [self.spatial_transform(np.clip(hv_seg[:,:,slice,None],0,1)) for slice in range(hv_seg.shape[2])]
        hv_img = torch.stack(slices, 0).permute(1, 0, 2, 3)
        if hv.segmentation is not None:
            hv_seg = torch.stack(segs, 0).permute(1, 0, 2, 3)
        # transform_end_time = time.time()

        if image_format == 'gray':
            hv_tensor = hv_img
        elif image_format == 'graynmask':
            assert hv.segmentation is not None, 'image_format is graynmask but segmentation is None'
            hv_tensor = torch.cat([hv_img, hv_seg])
        else:
            raise ValueError('image_format should be gray or graynmask')
        
        # loading_time = loading_end_time - start_time
        # rotation_time = rotation_end_time - loading_end_time
        # transform_time = transform_end_time - rotation_end_time
        # self.data_timer["loading_time"] += loading_time
        # self.data_timer["rotation_time"] += rotation_time
        # self.data_timer["transform_time"] += transform_time
        
        return hv_tensor
    
    def reset_timer(self):
        self.data_timer = {"loading_time": 0, "rotation_time": 0, "transform_time": 0, "total_time": 0}
    
    def __getitem__(self, index):
        # start_time = time.time()
        if isinstance(self.target_type, list):
            target = [self.data[index][t] for t in self.target_type]
        else:
            target = self.data[index][self.target_type]

        input_tensors = []
        table_index = 0
        for i, input in enumerate(self.input_types):
            if input == 'gray' or input == 'graynmask':
                if i in self.block_input:
                    path = self.mean_image
                else:
                    path = self.data[index]['image']
                img = self.__loading_hv(path, input).float()
                input_tensors.append(img)
            elif input == 'table':
                if i in self.block_input:
                    covariates_i = self.covariates_mean[table_index].clone().detach()
                else:
                    try:
                        covariates_i = torch.tensor(self.covariates[table_index].loc[self.mri_ids[table_index]==str(self.data[index]['mri_id'])].values).view(-1,).float()
                    except:
                        print('cannot load {} from table'.format(self.data[index]['mri_id']))
                if self.normalize_table_data:
                    covariates_i = (covariates_i - self.covariates_mean[table_index]) / self.covariates_std[table_index]
                input_tensors.append(covariates_i)
                table_index = table_index + 1
            else:
                raise ValueError('input_type should be gray, graynmask or table')
        if len(input_tensors) == 1:
            input_tensors = input_tensors[0]
        
        if self.target_transform is not None:
            target = self.target_transform(torch.tensor(target))
        
        # end_time = time.time()
        # self.data_timer["total_time"] += end_time - start_time
        return input_tensors, target

    def __len__(self):
        return len(self.data)
