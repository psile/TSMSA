import argparse
import time
from torch.autograd import Variable
from torch.utils.data import DataLoader
from net import Net
from dataset import *
import matplotlib.pyplot as plt
from metrics import *
import numpy as np
import os
import torch.nn.functional as F
from mshf_loss import *
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
parser = argparse.ArgumentParser(description="PyTorch BasicIRSTD test (multi + fps)")

parser.add_argument("--model_names", default=['proposed_triple'], type=list, #proposed_triple
                    help="model_name")
parser.add_argument("--pth_dirs", default=['NUDTMIRSDT_proposed_triple/proposed_triple_80.pth.tar'], type=list, help="checkpoint dir")
parser.add_argument("--dataset_dir", default='/home/pengshuang/Public/NUDT_MIRSDT/', type=str, help="train_dataset_dir")
parser.add_argument("--dataset_names", default=['NUDTMIRSDT'], type=list,
                    help="dataset_name")
parser.add_argument("--img_norm_cfg", default=None, type=dict,
                    help="specific a img_norm_cfg")
parser.add_argument("--seed", type=int, default=42, help="seed")
parser.add_argument("--save_img", default=True, type=bool, help="save image of or not")
parser.add_argument("--save_img_dir", type=str, default='./results/', help="path of saved image")
parser.add_argument("--save_log", type=str, default='./log/', help="path of saved .pth")
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--val_annotation_path", default='test_NUDTMIRSDT.txt', type=str, help="val annotation txt")
parser.add_argument("--threads", type=int, default=1, help="Number of threads for data loader to use")
parser.add_argument("--fps_warmup", type=int, default=20, help="warmup iterations ignored for fps")
global optr
opt = parser.parse_args()

seed_pytorch(opt.seed)
miou = 0
pd = 0
metric = 0
best_metric = 0


class ROCMetric():
    def __init__(self, nclass, bins):
        super(ROCMetric, self).__init__()
        self.nclass = nclass
        self.bins = bins
        self.tp_arr = np.zeros(self.bins + 1)
        self.pos_arr = np.zeros(self.bins + 1)
        self.fp_arr = np.zeros(self.bins + 1)
        self.neg_arr = np.zeros(self.bins + 1)
        self.class_pos = np.zeros(self.bins + 1)

    def update(self, preds, labels):
        for iBin in range(self.bins + 1):
            score_thresh = (iBin + 0.0) / self.bins
            i_tp, i_pos, i_fp, i_neg, i_class_pos = cal_tp_pos_fp_neg(preds, labels, self.nclass, score_thresh)
            self.tp_arr[iBin] += i_tp
            self.pos_arr[iBin] += i_pos
            self.fp_arr[iBin] += i_fp
            self.neg_arr[iBin] += i_neg
            self.class_pos[iBin] += i_class_pos

    def get(self):
        tp_rates = self.tp_arr / (self.pos_arr + 0.001)
        fp_rates = self.fp_arr / (self.neg_arr + 0.001)
        recall = self.tp_arr / (self.pos_arr + 0.001)
        precision = self.tp_arr / (self.class_pos + 0.001)
        return tp_rates, fp_rates, recall, precision


def cal_tp_pos_fp_neg(output, target, nclass, score_thresh):
    predict = (torch.sigmoid(output) > score_thresh).float()
    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")

    intersection = predict * ((predict == target).float())
    tp = intersection.sum()
    fp = (predict * ((predict != target).float())).sum()
    tn = ((1 - predict) * ((predict == target).float())).sum()
    fn = (((predict != target).float()) * (1 - predict)).sum()
    pos = tp + fn
    neg = fp + tn
    class_pos = tp + fp
    return tp, pos, fp, neg, class_pos


class seqDatasetval(Dataset):
    def __init__(self, dataset_dir, dataset_txt, image_size, num_frame=5, type='train', img_norm_cfg=None, train_dataset_name='MWIRSTD'):
        super(seqDatasetval, self).__init__()
        self.dataset_path = dataset_dir
        self.img_idx = []
        self.anno_idx = []
        self.image_size = image_size
        self.num_frame = num_frame
        if type == 'train':
            self.txt_path = dataset_txt
            self.aug = True
        else:
            self.txt_path = dataset_txt
            self.aug = False
        with open(self.txt_path) as f:
            data_lines = f.readlines()
            self.length = len(data_lines)
            for line in data_lines:
                line = line.strip('\n').split()
                self.img_idx.append(line[0])
        if img_norm_cfg is None:
            self.img_norm_cfg = get_img_norm_cfg(train_dataset_name, dataset_dir)
        else:
            self.img_norm_cfg = img_norm_cfg

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        images, masks, [h, w], file_name, mask_origin = self.get_data(index)
        return images, masks, [h, w], file_name, mask_origin

    def get_data(self, index):
        image_data = []
        mask_data = []
        h, w = self.image_size[0], self.image_size[1]
        file_name = self.img_idx[index]

        image_id = int(file_name.split("/")[-1][:-4])
        image_path = file_name.replace(file_name.split("/")[-1], '')
        mask_path = image_path.replace(image_path.split("/")[0], 'masks')
        image_dir = os.path.join(self.dataset_path, image_path)
        mask_dir = os.path.join(self.dataset_path, mask_path)

        mask_origin = Image.open(mask_dir + '%d.png' % max(image_id, 0))
        mask_origin = np.array(mask_origin, dtype=np.float32) / 255.0
        mask_origin = torch.from_numpy(np.ascontiguousarray(mask_origin))
        if len(mask_origin.shape) > 2:
            mask_origin = mask_origin[:, :, 0]
        mask_origin = mask_origin.unsqueeze(0)

        for id in range(0, self.num_frame):
            try:
                img = Image.open(image_dir + '%d.bmp' % max(image_id - id, 0)).convert('I').resize((512, 512), resample=Image.BILINEAR)
            except Exception:
                try:
                    img = Image.open(image_dir + '%d.jpg' % max(image_id - id, 0)).convert('I').resize((512, 512), resample=Image.BILINEAR)
                except Exception:
                    img = Image.open(image_dir + '%d.png' % max(image_id - id, 0)).convert('I').resize((512, 512), resample=Image.BILINEAR)

            mask = Image.open(mask_dir + '%d.png' % max(image_id - id, 0)).resize((512, 512), resample=Image.NEAREST)
            img = Normalized(np.array(img, dtype=np.float32), self.img_norm_cfg)
            mask = np.array(mask, dtype=np.float32) / 255.0
            if len(mask.shape) > 2:
                mask = mask[:, :, 0]
            img = PadImg(img)
            mask = PadImg(mask)
            img_patch, mask_patch = img, mask
            img_patch = torch.from_numpy(np.ascontiguousarray(img_patch))
            mask_patch = torch.from_numpy(np.ascontiguousarray(mask_patch))
            image_data.append(img_patch)
            mask_data.append(mask_patch)

        image_data = image_data[::-1]
        mask_data = mask_data[::-1]
        image_data = torch.stack(image_data)
        mask_data = torch.stack(mask_data)
        return image_data, mask_data, [h, w], file_name, mask_origin


from tqdm import tqdm


def test(save_pth, best_metric):
    val_annotation_path = opt.val_annotation_path
    dataset_dir = opt.dataset_dir
    input_shape = [512, 512]
    test_set = seqDatasetval(dataset_dir, val_annotation_path, input_shape, 5, 'val', train_dataset_name=opt.dataset_name)
    test_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)
    net = Net(model_name=opt.model_name, mode='test').cuda()
    #pdb.set_trace()
    ckpt = torch.load(save_pth)
    net.load_state_dict(ckpt['state_dict'])
    net.eval()

    eval_mIoU = mIoU()
    eval_PD_FA = PD_FA()
    eROC = ROCMetric(1, 100)
    infer_times = []
    with torch.no_grad():
        for idx_iter, (img, gt_mask, size, img_dir, mask_origin) in enumerate(tqdm(test_loader)):
            gt_mask = mask_origin

            img = Variable(img).cuda()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = net.forward(img)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            if idx_iter >= opt.fps_warmup:
                infer_times.append(t1 - t0)

            pred = pred[:, :, :size[0], :size[1]]

            _, _, h, w = gt_mask.shape
            size = (torch.tensor(h), torch.tensor(w))
            pred = F.interpolate(pred, size=size, mode='nearest')

            gt_mask = (gt_mask[:, -1]).unsqueeze(1)
            gt_mask = gt_mask[:, :, :size[0], :size[1]]
            eval_mIoU.update((pred > opt.threshold).cpu(), gt_mask)
            eval_PD_FA.update((pred[0, 0, :, :] > opt.threshold).cpu(), gt_mask[0, 0, :, :], size)
            # 与原脚本一致，默认不写 ROC
            # eROC.update(pred, gt_mask.cuda())

    results1 = eval_mIoU.get()
    results2 = eval_PD_FA.get()
    miou = results1[1]
    pd = results2[0]
    metric = 0.5 * (miou + pd)
    if metric > best_metric:
        best_metric = metric

    if len(infer_times) > 0:
        avg_ms = (sum(infer_times) / len(infer_times)) * 1000.0
        fps = 1.0 / (sum(infer_times) / len(infer_times))
    else:
        avg_ms = 0.0
        fps = 0.0

    print("pixAcc, mIoU:\t" + str(results1))
    print("PD, FA:\t" + str(results2))
    print("metic:\t" + str(metric))
    print("best metic:\t" + str(best_metric))
    print("avg infer time (ms):\t" + str(avg_ms))
    print("FPS:\t" + str(fps))
    return best_metric


if __name__ == '__main__':
    opt.f = open(opt.save_log + '/' + opt.model_names[0] + '_' + opt.dataset_names[0] + '_' + 'test_512_512.txt', 'w')
    best_metric = 0
    if opt.pth_dirs is None:
        opt.save_img = False
        folder_path = 'log/' + opt.dataset_names[0] + '_' + opt.model_names[0]
        opt.pth_dirs = []
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.endswith('.pth.tar'):
                    full_path = os.path.join(root, file)
                    opt.pth_dirs.append(full_path)

        for model_name in opt.model_names:
            for dataset_name in opt.dataset_names:
                for pth_dir in opt.pth_dirs:
                    if dataset_name in pth_dir and model_name in pth_dir:
                        opt.dataset_name = dataset_name
                        opt.model_name = model_name
                        print(pth_dir)
                        opt.f.write(pth_dir)
                        print(opt.dataset_name)
                        opt.f.write(opt.dataset_name + '\n')
                        best_metric = test(pth_dir, best_metric)
                        print('\n')
                        opt.f.write('\n')
        opt.f.close()
    else:
        for model_name in opt.model_names:
            for dataset_name in opt.dataset_names:
                for pth_dir in opt.pth_dirs:
                    if dataset_name in pth_dir and model_name in pth_dir:
                        opt.dataset_name = dataset_name
                        opt.model_name = model_name
                        print(pth_dir)
                        opt.f.write(pth_dir)
                        print(opt.dataset_name)
                        opt.f.write(opt.dataset_name + '\n')
                        #pth_dir = opt.save_log + pth_dir
                        pth_dir='/home/pengshuang/detect/LS_weight/log/'+pth_dir
                        best_metric = test(pth_dir, best_metric)
                        print('\n')
                        opt.f.write('\n')
        opt.f.close()
