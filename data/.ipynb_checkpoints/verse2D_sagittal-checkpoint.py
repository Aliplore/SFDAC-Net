
import os
import glob

from torch.utils.data import Dataset
import torch.nn.functional as F
import torch
import PIL.Image as Image
import numpy as np
import pickle
from util.util_tools import MyCommon
class DatasetVerse2D_Sagittal(Dataset):  # task1 (Axial):num=248, task2 (Sagittal):num=126
    def __init__(self, datapath, fold, transform, split, shot, num=248):
        self.split = split
        self.benchmark = 'verse2D_sagittal'
        self.shot = shot
        self.num = num
        self.file_sets = set()

        self.base_path = os.path.join(datapath, 'Verse2D/2')
        self.img_path = os.path.join(self.base_path, 'image')
        self.ann_path = os.path.join(self.base_path, 'mask')

        self.categories = ['1']
        self.class_ids = range(0, 1)
        self.img_metadata_classwise = self.build_img_metadata_classwise()

        self.transform = transform

    def __len__(self):
        return self.num
        
    def set_exclude_file(self, file_sets):
        self.file_sets = file_sets
    
    def get_data_and_mask(self, pkl_name):
        pkl = pkl_name +  '.pkl'
        with open(pkl, "rb") as f:
            image_label_mask = pickle.load(f)
        # query_img = Image.fromarray(image_label_mask["image"])
        # query_label = Image.fromarray(image_label_mask["label"])
        query_masks = np.asarray([MyCommon.rle_to_mask(one)
                                 for one in image_label_mask["masks_target"]], dtype=np.int8)

        # print("@@@@@@@@@@@@@@@@@@", query_masks.shape)
        return query_masks
        
    def __getitem__(self, idx):
        query_name, support_names, class_sample = self.sample_episode(idx)
        query_img, query_mask, support_imgs, support_masks,\
             query_sam, support_sams = self.load_frame(query_name, support_names)

        query_img = self.transform(query_img)
        query_mask = F.interpolate(query_mask.unsqueeze(0).unsqueeze(0).float(), query_img.size()[-2:], mode='nearest').squeeze()

        support_imgs = torch.stack([self.transform(support_img) for support_img in support_imgs])

        support_masks_tmp = []
        for smask in support_masks:
            smask = F.interpolate(smask.unsqueeze(0).unsqueeze(0).float(), support_imgs.size()[-2:], mode='nearest').squeeze()
            support_masks_tmp.append(smask)
        support_masks = torch.stack(support_masks_tmp)

        qry_sam_masks = torch.tensor(query_sam)
        #qry_sam_masks = F.interpolate(qry_sam_masks.unsqueeze(0).float(), query_img.size()[-2:], mode='nearest').squeeze()

        support_sam_masks = [torch.tensor(support_sam) for support_sam in support_sams]
        support_sam_masks = torch.stack(support_sam_masks, dim = 0) # shot x 40 x H X W
        #support_sam_masks = F.interpolate(support_sam_masks.float(), query_img.size()[-2:], mode='nearest')

        return support_imgs, support_masks, query_img, query_mask, class_sample, support_names, query_name, qry_sam_masks, support_sam_masks

    def load_frame(self, query_name, support_names):
        query_mask = self.read_mask(query_name)
        support_masks = [self.read_mask(name) for name in support_names]

        query_id0 = query_name.split('/')[-1].split('.')[0]
        
        query_id = query_name[:-4] + '.png'
        query_img = Image.open(os.path.join(self.img_path, os.path.basename(query_id))).convert('RGB')
        
        support_ids = []
        for name in support_names:
            support_ids.append(os.path.basename(name)[:-4] + '.png')

        support_names = [os.path.join(self.img_path, sid) for sid in support_ids]
        support_imgs = [Image.open(name).convert('RGB') for name in support_names]
        support_ids0 = [name.split('/')[-1].split('.')[0] for name in support_names]

        query_sam = self.get_data_and_mask(os.path.join(self.base_path, 'SAM_verse2D_sagittal', 'train', 'sam_mask_vit_b_t50_p32_s50', query_id0))
        support_sams =[self.get_data_and_mask(os.path.join(self.base_path, 'SAM_verse2D_sagittal', 'train', 'sam_mask_vit_b_t50_p32_s50',supp_id)) for supp_id in support_ids0]
        
        return query_img, query_mask, support_imgs, support_masks, query_sam, support_sams

    def read_mask(self, img_name):
        mask = torch.tensor(np.array(Image.open(img_name).convert('L')))
        mask[mask < 128] = 0
        mask[mask >= 128] = 1
        return mask

    def sample_episode(self, idx):
        class_id = idx % len(self.class_ids) # 
        class_sample = self.categories[class_id]

        while True:
            query_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
            if query_name not in self.file_sets: break
        support_names = []
        while True:  # keep sampling support set if query == support
            support_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
            if query_name != support_name: support_names.append(support_name)
            if len(support_names) == self.shot: break

        return query_name, support_names, class_id

    def build_img_metadata_classwise(self):
        img_metadata_classwise = {}
        for cat in self.categories:
            img_metadata_classwise[cat] = []

        build_path = self.ann_path
        
        for cat in self.categories:
            img_paths = sorted([path for path in glob.glob('%s/*' % build_path)])
            for img_path in img_paths:
                if os.path.basename(img_path).split('.')[1] == 'png':
                    img_metadata_classwise[cat] += [img_path]

        print('Total (%s) %s images are : %d' % (self.split, self.benchmark, self.__len__()))
        return img_metadata_classwise

