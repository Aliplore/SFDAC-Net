from model.SFDAC_Net import SFDAC_Net
from util.utils import count_params, set_seed, mIOU
from util.vis import Visualizer
import argparse
import os
import torch
from torch.nn import DataParallel
from tqdm import tqdm
import glob
from SAM2pred import SAM_pred
from data.dataset import FSSDataset
import numpy as np
import cv2
import torch.nn.functional as F

torch.autograd.set_detect_anomaly(True)
cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(0)
# os.environ["CUDA_VISIBLE_DEVICES"] = '0,1'
from torchvision.utils import save_image


def parse_args():
    parser = argparse.ArgumentParser(description='IFA for CD-FSS')
    # basic arguments
    parser.add_argument('--data-root', type=str, default=r"../Datasets", help='root path of training dataset')
    parser.add_argument('--dataset', type=str, default='fss',
                        choices=['fss', 'deepglobe', 'isic', 'lung', 'verse2D_axial', 'verse2D_sagittal'], help='training dataset')
    parser.add_argument('--batch-size', type=int, default=6, help='batch size of training') # dg_1shot: 6 ; dg_5shot: 6; isic_1shot: 6; isic_5shot: 6
    parser.add_argument('--shot', type=int, default=1, help='number of support pairs')
    parser.add_argument('--vis', dest='vis', action='store_true', default=False)

    parser.add_argument('--backbone', type=str, choices=['resnet50', 'resnet101'], default='resnet50', help='backbone of semantic segmentation model')
    parser.add_argument('--refine', dest='refine', action='store_true', default=True)
    parser.add_argument('--seed', type=int, default=0, help='random seed to generate tesing samples')
    parser.add_argument("--sam_type", type=str, default="vit_b")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--ckpt", type=str, default="pretrained_model/SAM/sam_vit_b_01ec64.pth")
    parser.add_argument("--positive_point", type=int, default=20)
    parser.add_argument("--negative_point", type=int, default=20)
    parser.add_argument("--point", type=int, default=20)
    parser.add_argument("--keep_num", type=int, default=10)
    parser.add_argument('--post_refine', dest='post_refine', action='store_true', default=True)

    args = parser.parse_args()
    return args

def evaluate(model, SAM, dataloader, args):
    tbar = tqdm(dataloader)

    if args.dataset == 'fss':
        num_classes = 1000
    elif args.dataset == 'deepglobe':
        num_classes = 6
    elif args.dataset == 'isic':
        num_classes = 3
    else:
        num_classes = 1

    metric = mIOU(num_classes)

    all_ious = []

    for i, (img_s_list, mask_s_list, img_q, mask_q, cls, _, id_q, qry_sam_masks, support_sam_masks) in enumerate(tbar):

        img_s_list = img_s_list.permute(1, 0, 2, 3, 4)
        mask_s_list = mask_s_list.permute(1, 0, 2, 3)
        support_sam_masks = support_sam_masks.permute(1, 0, 2, 3, 4)

        img_s_list = img_s_list.numpy().tolist()
        mask_s_list = mask_s_list.numpy().tolist()
        support_sam_masks = support_sam_masks.numpy().tolist()

        img_q, mask_q, qry_sam_masks = img_q.cuda(), mask_q.cuda(), qry_sam_masks.cuda()

        for k in range(len(img_s_list)):
            img_s_list[k], mask_s_list[k], support_sam_masks[k] = torch.Tensor(img_s_list[k]), torch.Tensor(
                mask_s_list[k]), torch.Tensor(support_sam_masks[k])
            img_s_list[k], mask_s_list[k], support_sam_masks[k] = img_s_list[k].cuda(), mask_s_list[k].cuda(), \
                                                                  support_sam_masks[k].cuda()

        cls = cls[0].item()
        cls = cls + 1

        with torch.no_grad():
            out_ls = model(img_s_list, mask_s_list, img_q, mask_q, qry_sam_masks, support_sam_masks)
            pred = torch.argmax(out_ls[0], dim=1)
            if args.post_refine:
                pred, _ = SAM(query_img=img_q, prediction=out_ls[0], origin_pred=out_ls[2])
                pred = torch.argmax(pred, dim=1)

            if args.vis:
                batch_ious = []
                for b in range(pred.shape[0]):
                    pred_b = (pred[b] == 1)  # 二值预测
                    mask_b = (mask_q[b] == 1)  # 二值真实mask
                    intersection = (pred_b & mask_b).sum().float()
                    union = (pred_b | mask_b).sum().float()
                    iou_val = (intersection / (union + 1e-6)).item()
                    batch_ious.append(iou_val)
                    all_ious.append(iou_val)

                spt_img_b = torch.stack([img_s_list[k] for k in range(len(img_s_list))], dim=1)
                spt_mask_b = torch.stack([mask_s_list[k] for k in range(len(mask_s_list))], dim=1)

                cls_ids = [cls - 1] * img_q.size(0)
                query_names = id_q  # id_q 是从 dataloader 返回的查询图像名称

                Visualizer.visualize_prediction_batch(
                    spt_img_b, spt_mask_b, img_q, mask_q, pred, cls_ids,
                    batch_idx=i, ious=batch_ious, query_names=query_names  # 传入IoU和查询图像名称
                )

        pred[pred == 1] = cls
        mask_q[mask_q == 1] = cls

        metric.add_batch(pred.cpu().numpy(), mask_q.cpu().numpy())

        current_miou = metric.evaluate() * 100.0
        tbar.set_description("Testing mIOU: %.2f%%" % current_miou)

    final_miou = metric.evaluate() * 100.0

    print(f'\n{"=" * 50}')
    print(f'Final Results:')
    print(f'  - mIOU: {final_miou:.2f}%')
    print(f'{"=" * 50}\n')

    return final_miou


def main():
    args = parse_args()
    print('\n' + str(args))

    # 初始化可视化器
    Visualizer.initialize(args.vis, vis_path=f'./vis_{args.dataset}/')

    FSSDataset.initialize(img_size=400, datapath=args.data_root)
    testdataset, testloader = FSSDataset.build_dataloader(args.dataset, args.batch_size, 4, '0', 'val', args.shot)

    model = SFDAC_Net(args.backbone, args.refine, args.shot, args)

    ### Please modify the following paths with your model path if needed.
    if args.dataset == 'deepglobe':
        if args.backbone == 'resnet50':
            if args.shot == 1:
                checkpoint_path = 'outdir/models/deepglobe/ifa_deepglobe_fine_1shot_0.001/resnet50_1shot_avg_51.75_fineture.pth'
                # checkpoint_path = 'outdir/models/deepglobe/ifa_deepglobe_fine_1shot_0.001/resnet50_1shot_49epoch_52.84.pth'
            if args.shot == 5:
                checkpoint_path = 'outdir/models/deepglobe/ifa_deepglobe_fine_5shot_0.001/resnet50_5shot_avg_56.43_fineture.pth'
    if args.dataset == 'isic':
        if args.backbone == 'resnet50':
            if args.shot == 1:
                # checkpoint_path = 'outdir/models/isic/ifa_fine_isic_1shot_0.001/resnet50_1shot_79.31.pth'
                checkpoint_path = 'outdir/models/isic/ifa_fine_isic_1shot_0.001/resnet50_1shot_avg_78.56_fineture.pth'
            if args.shot == 5:
                checkpoint_path = 'outdir/models/isic/ifa_isic_fine_5shot_0.001_12/resnet50_5shot_avg_82.12_fineture.pth'
    if args.dataset == 'lung':
        if args.backbone == 'resnet50':
            if args.shot == 1:
                checkpoint_path = 'outdir/models/isic/ifa_isic_fine_lung/resnet50_1shot_86.17.pth'
            if args.shot == 5:
                checkpoint_path = ''
    if args.dataset == 'fss':
        if args.backbone == 'resnet50':
            if args.shot == 1:
                checkpoint_path = 'outdir/models/fss/ifa_fss_fine_1shot_0.0003_16/resnet50_1shot_avg_82.99_fineture.pth'
            if args.shot == 5:
                checkpoint_path = 'outdir/models/fss/ifa_fss_fine_5shot_0.0003_12/resnet50_5shot_avg_84.17_fineture.pth'
    if args.dataset == 'verse2D_axial':
        if args.backbone == 'resnet50':
            if args.shot == 1:
                # checkpoint_path = 'outdir/models/verse2D_axial/ifa_verse2D_fine_verse2D_axial_1shot_0.001_bsz16/resnet50_1shot_75.62.pth'
                # checkpoint_path = 'outdir/models/verse2D_axial/resnet50_1shot_21.27.pth'
                # checkpoint_path = 'outdir/models/verse2D_axial/resnet50_1shot_22.99.pth'
                checkpoint_path = 'outdir/models/verse2D_axial/ifa_verse2D_fine_verse2D_axial_1shot_0.001_bsz16/resnet50_1shot_70.61.pth'
            if args.shot == 5:
                checkpoint_path = ''
    if args.dataset == 'verse2D_sagittal':
        if args.backbone == 'resnet50':
            if args.shot == 1:
                # checkpoint_path = 'outdir/models/verse2D_sagittal/ifa_isic_fine_verse2D_sagittal_1shot_0.001_12/resnet50_1shot_68.58.pth'
                # checkpoint_path = 'outdir/models/verse2D_sagittal/resnet50_1shot_29.49.pth'
                checkpoint_path = 'outdir/models/verse2D_sagittal/resnet50_1shot_31.83.pth'
            if args.shot == 5:
                checkpoint_path = ''
                
    print('Evaluating model:', checkpoint_path)

    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint,strict=False)
    SAM = SAM_pred(args)

    print('\nParams: %.1fM' % count_params(model))

    # best_model = DataParallel(model).cuda()
    best_model = model.cuda()
    SAM = SAM.cuda()
    SAM = SAM.eval()
    print('\nParams: %.1fM' % count_params(model))

    print('\nEvaluating...')
    model.eval()
    set_seed(args.seed)
    miou = evaluate(best_model, SAM, testloader, args)

if __name__ == '__main__':
    main()