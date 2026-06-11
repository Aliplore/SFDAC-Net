import os
import glob
import random
import pickle
import numpy as np
import PIL.Image as Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import albumentations as A
from util.util_tools import MyCommon

class DatasetVerse2D_Sagittal_IFA(Dataset):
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

        # IFA 几何变换：用于 Image, Mask 和 SAM Masks
        self.q_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90()
        ])

        # IFA 色彩变换：仅用于 Query Image
        self.q_transform2 = A.Compose([
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1)
        ])

    def __len__(self):
        return self.num

    def get_data_and_mask(self, pkl_name):
        pkl = pkl_name + '.pkl'
        try:
            with open(pkl, "rb") as f:
                image_label_mask = pickle.load(f)
            # 根据你之前的代码，SAM mask 的 key 可能是 "masks_target"
            query_masks = np.asarray([MyCommon.rle_to_mask(one)
                                    for one in image_label_mask["masks_target"]], dtype=np.int8)
            return query_masks
        except FileNotFoundError:
            # 如果找不到文件，返回一个占位符（40, H, W），防止报错
            return np.zeros((40, 256, 256), dtype=np.int8)

    def __getitem__(self, idx):
        # 1. 采样名字
        query_name_raw, support_names, class_sample = self.sample_episode(idx)
        
        # 2. 加载原始数据（包括 SAM 掩码）
        _, _, support_imgs_raw, support_masks_raw, _, support_sams_raw = self.load_frame(query_name_raw, support_names)

        # 3. IFA 核心：从 Support 集中随机选一个作为 Query 母本
        s_idx = 0 if self.shot == 1 else random.randint(0, self.shot - 1)
        
        q_img_base = np.array(support_imgs_raw[s_idx])
        q_mask_base = np.array(support_masks_raw[s_idx])
        q_sam_base = support_sams_raw[s_idx] # shape: (40, H, W)

        # --- 核心修复：确保所有 mask 尺寸与 image 一致 ---
        # 1. 检查并缩放 GT Mask
        h, w = q_img_base.shape[:2]
        if q_mask_base.shape[:2] != (h, w):
            q_mask_base = np.array(Image.fromarray(q_mask_base).resize((w, h), resample=Image.NEAREST))

        # 2. 检查并缩放 SAM Masks
        # 如果 q_sam_base 是 numpy 数组且尺寸不对
        if q_sam_base.shape[1:] != (h, w):
            # 将 (40, H, W) 转换为 (H, W, 40) 以便 resize，或者逐层 resize
            temp_sam = []
            for m in q_sam_base:
                resized_m = np.array(Image.fromarray(m).resize((w, h), resample=Image.NEAREST))
                temp_sam.append(resized_m)
            q_sam_base = np.stack(temp_sam, axis=0)
        # ----------------------------------------------

        # 4. 准备同步变换的 Targets
        # SAM 通常有 40 个 mask，我们需要把它们都加入 albumentations 的变换队列
        num_sam = q_sam_base.shape[0]
        sam_dict = {f'mask{i}': q_sam_base[i] for i in range(num_sam)}
        sam_dict['gt_mask'] = q_mask_base
        
        additional_targets = {f'mask{i}': 'mask' for i in range(num_sam)}
        additional_targets['gt_mask'] = 'mask'
        
        # 应用几何变换
        dynamic_transform = A.Compose(self.q_transform.transforms, additional_targets=additional_targets)
        transformed = dynamic_transform(image=q_img_base, **sam_dict)

        # 5. 提取变换后的数据
        query_img_arr = transformed['image']
        query_mask_arr = transformed['gt_mask']
        qry_sam_masks = np.stack([transformed[f'mask{i}'] for i in range(num_sam)], axis=0)

        # 6. 色彩增强并转为 Tensor
        query_img_color = self.q_transform2(image=query_img_arr)['image']
        query_img = self.transform(Image.fromarray(query_img_color))
        
        query_mask = torch.from_numpy(query_mask_arr).float()
        query_mask = F.interpolate(query_mask.unsqueeze(0).unsqueeze(0), 
                                   query_img.size()[-2:], mode='nearest').squeeze()

        qry_sam_masks = torch.from_numpy(qry_sam_masks).float()
        # 如需要插值 SAM 掩码，取消下行注释
        # qry_sam_masks = F.interpolate(qry_sam_masks.unsqueeze(0), query_img.size()[-2:], mode='nearest').squeeze()

        # 7. 处理 Support Tensor 组
        support_imgs = torch.stack([self.transform(s_img) for s_img in support_imgs_raw])
        support_masks_tmp = []
        for smask in support_masks_raw:
            smask = smask.float() if isinstance(smask, torch.Tensor) else torch.from_numpy(np.array(smask)).float()
            smask = F.interpolate(smask.unsqueeze(0).unsqueeze(0), 
                                  support_imgs.size()[-2:], mode='nearest').squeeze()
            support_masks_tmp.append(smask)
        support_masks = torch.stack(support_masks_tmp)

        # Support SAM masks
        support_sam_masks = torch.stack([torch.tensor(ss) for ss in support_sams_raw], dim=0)

        return support_imgs, support_masks, query_img, query_mask.long(), class_sample, support_names, support_names[s_idx], qry_sam_masks, support_sam_masks

    def load_frame(self, query_name, support_names):
        # 加载掩码
        query_mask = self.read_mask(query_name)
        support_masks = [self.read_mask(name) for name in support_names]

        # 处理 ID 用于 SAM 路径
        query_id0 = query_name.split('/')[-1].split('.')[0]
        query_id = query_name[:-4] + '.png'
        query_img = Image.open(os.path.join(self.img_path, os.path.basename(query_id))).convert('RGB')
        
        support_ids = []
        for name in support_names:
            support_ids.append(os.path.basename(name)[:-4] + '.png')

        support_real_names = [os.path.join(self.img_path, sid) for sid in support_ids]
        support_imgs = [Image.open(name).convert('RGB') for name in support_real_names]
        
        # 加载 SAM Pickle
        sam_dir = os.path.join(self.base_path, 'SAM_verse2D_sagittal', 'train', 'sam_mask_vit_b_t50_p32_s50')
        query_sam = self.get_data_and_mask(os.path.join(sam_dir, query_id0))
        
        support_ids0 = [os.path.basename(name).split('.')[0] for name in support_names]
        support_sams = [self.get_data_and_mask(os.path.join(sam_dir, sid)) for sid in support_ids0]
        
        return query_img, query_mask, support_imgs, support_masks, query_sam, support_sams

    def read_mask(self, img_name):
        mask = torch.tensor(np.array(Image.open(img_name).convert('L')))
        mask[mask < 128] = 0
        mask[mask >= 128] = 1
        return mask

    def sample_episode(self, idx):
        class_id = idx % len(self.class_ids)
        class_sample = self.categories[class_id]

        while True:
            query_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
            if query_name not in self.file_sets: break
            
        support_names = []
        while len(support_names) < self.shot:
            support_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
            if query_name != support_name:
                support_names.append(support_name)
        return query_name, support_names, class_id

    def build_img_metadata_classwise(self):
        img_metadata_classwise = {cat: [] for cat in self.categories}
        for cat in self.categories:
            img_paths = sorted(glob.glob(os.path.join(self.ann_path, '*.png')))
            img_metadata_classwise[cat] = img_paths
        print('Total (%s) %s images are : %d' % (self.split, self.benchmark, len(img_paths)))
        return img_metadata_classwise