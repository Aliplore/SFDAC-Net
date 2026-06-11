# util/vis.py
r""" Visualize model predictions for GPRN """

import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms


class Visualizer:
    """可视化工具类，用于GPRN模型的预测结果可视化"""

    @classmethod
    def initialize(cls, visualize, vis_path='./vis_results/'):
        """
        初始化可视化器

        Args:
            visualize: 是否启用可视化
            vis_path: 可视化结果保存路径
        """
        cls.visualize = visualize
        if not visualize:
            return

        cls.colors = {
            'red': (255, 50, 50),
            'blue': (102, 140, 255),
            'green': (50, 255, 50),
            'yellow': (255, 255, 50)
        }
        for key, value in cls.colors.items():
            cls.colors[key] = tuple([c / 255 for c in cls.colors[key]])

        cls.mean_img = [0.485, 0.456, 0.406]
        cls.std_img = [0.229, 0.224, 0.225]
        cls.to_pil = transforms.ToPILImage()
        cls.vis_path = vis_path
        if not os.path.exists(cls.vis_path):
            os.makedirs(cls.vis_path)

        print(f'Visualization initialized, saving to: {cls.vis_path}')

    @classmethod
    def to_numpy(cls, tensor, type='img'):
        """将tensor转换为numpy数组"""
        if type == 'img':
            tensor = cls.unnormalize(tensor)
            return np.array(cls.to_pil(tensor)).astype(np.uint8)
        elif type == 'mask':
            return np.array(tensor).astype(np.uint8)
        else:
            raise Exception('Undefined tensor type: %s' % type)

    @classmethod
    def unnormalize(cls, img):
        """反归一化图像"""
        img = img.clone()
        for im_channel, mean, std in zip(img, cls.mean_img, cls.std_img):
            im_channel.mul_(std).add_(mean)
        return img

    @classmethod
    def apply_mask(cls, image, mask, color, alpha=0.5):
        """将mask应用到图像上"""
        image = image.copy()
        for c in range(3):
            image[:, :, c] = np.where(
                mask == 1,
                image[:, :, c] * (1 - alpha) + alpha * color[c] * 255,
                image[:, :, c]
            )
        return image

    @classmethod
    def merge_images_horizontal(cls, pil_imgs):
        """水平拼接多个PIL图像"""
        canvas_width = sum([pil.size[0] for pil in pil_imgs])
        canvas_height = max([pil.size[1] for pil in pil_imgs])
        canvas = Image.new('RGB', (canvas_width, canvas_height))

        xpos = 0
        for pil in pil_imgs:
            canvas.paste(pil, (xpos, 0))
            xpos += pil.size[0]

        return canvas

    @classmethod
    def visualize_prediction_batch(cls, spt_imgs, spt_masks, qry_imgs, qry_masks, pred_masks,
                                   cls_ids, batch_idx, ious=None, query_names=None):
        """
        可视化batch预测结果

        Args:
            spt_imgs: 支持图像 [batch, shot, C, H, W]
            spt_masks: 支持mask [batch, shot, H, W]
            qry_imgs: 查询图像 [batch, C, H, W]
            qry_masks: 查询mask [batch, H, W]
            pred_masks: 预测mask [batch, H, W] (值为0或1)
            cls_ids: 类别ID [batch]
            batch_idx: batch索引
            ious: 每个样本的IoU值 [batch]
            query_names: 查询图像名称列表 [batch]
        """
        if not cls.visualize:
            return

        # 移到CPU
        spt_imgs = spt_imgs.cpu()
        spt_masks = spt_masks.cpu()
        qry_imgs = qry_imgs.cpu()
        qry_masks = qry_masks.cpu()
        pred_masks = pred_masks.cpu()

        batch_size = qry_imgs.shape[0]
        shot = spt_imgs.shape[1]

        for sample_idx in range(batch_size):
            # 获取当前样本的支持图像和mask
            support_imgs = [spt_imgs[sample_idx, k] for k in range(shot)]
            support_masks = [spt_masks[sample_idx, k] for k in range(shot)]

            query_img = qry_imgs[sample_idx]
            query_mask = qry_masks[sample_idx]
            pred_mask = pred_masks[sample_idx]
            class_id = cls_ids[sample_idx]

            iou = ious[sample_idx] if ious is not None else None

            # 获取查询图像名称
            query_name = None
            if query_names is not None and sample_idx < len(query_names):
                query_name = query_names[sample_idx]
                # 提取文件名（去掉路径和扩展名）
                if isinstance(query_name, str):
                    query_name = os.path.splitext(os.path.basename(query_name))[0]

            cls.visualize_prediction(
                support_imgs=support_imgs,
                support_masks=support_masks,
                query_img=query_img,
                query_mask=query_mask,
                pred_mask=pred_mask,
                class_id=class_id,
                batch_idx=batch_idx,
                sample_idx=sample_idx,
                iou=iou,
                query_name=query_name
            )

    @classmethod
    def visualize_prediction(cls, support_imgs, support_masks, query_img, query_mask,
                             pred_mask, class_id, batch_idx, sample_idx, iou=None,
                             support_color='blue', pred_color='red', gt_color='green',
                             query_name=None):
        """可视化单个样本的预测结果"""
        if not cls.visualize:
            return

        spt_color = cls.colors.get(support_color, cls.colors['blue'])
        pred_color = cls.colors.get(pred_color, cls.colors['red'])
        gt_color = cls.colors.get(gt_color, cls.colors['green'])

        # 处理支持图像
        spt_imgs = [cls.to_numpy(spt_img, 'img') for spt_img in support_imgs]
        spt_masks = [cls.to_numpy(spt_mask, 'mask') for spt_mask in support_masks]

        spt_masked_pils = []
        for spt_img, spt_mask in zip(spt_imgs, spt_masks):
            masked_img = cls.apply_mask(spt_img, spt_mask, spt_color)
            spt_masked_pils.append(Image.fromarray(masked_img))

        # 处理查询图像
        qry_img = cls.to_numpy(query_img, 'img')
        qry_mask = cls.to_numpy(query_mask, 'mask')
        pred_mask_np = cls.to_numpy(pred_mask, 'mask')

        pred_masked_pil = Image.fromarray(cls.apply_mask(qry_img, pred_mask_np, pred_color))
        gt_masked_pil = Image.fromarray(cls.apply_mask(qry_img, qry_mask, gt_color))

        # 合并所有图像
        all_images = spt_masked_pils + [pred_masked_pil, gt_masked_pil]
        merged_pil = cls.merge_images_horizontal(all_images)

        # 构建文件名，包含查询图像名称
        if query_name is not None:
            name_prefix = f"{query_name}_"
        else:
            name_prefix = ""

        if iou is not None:
            iou_str = f"_iou-{iou:.4f}"
        else:
            iou_str = ""

        filename = f'{name_prefix}batch_{batch_idx:04d}_sample_{sample_idx:02d}_class_{class_id}{iou_str}.jpg'

        save_path = os.path.join(cls.vis_path, filename)
        merged_pil.save(save_path)