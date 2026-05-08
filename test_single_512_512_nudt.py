import argparse
from torch.autograd import Variable
from torch.utils.data import DataLoader
from net import Net

import matplotlib.pyplot as plt
from metrics import *
from utils import *
import os
import time
import pdb
from torchvision.transforms import ToTensor
from PIL import Image
import torch.nn.functional as F
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
parser = argparse.ArgumentParser(description="PyTorch BasicIRSTD test")
parser.add_argument("--model_names", default=['SCTransNet'], type=list, 
                    help="model_name: 'ACM', 'ALCNet', 'DNANet', 'ISNet', 'UIUNet', 'RDIAN', 'ISTDU-Net', 'U-Net', 'RISTDnet'")#['ACM', 'ALCNet','DNANet', 'ISNet', 'RDIAN', 'ISTDU-Net']
parser.add_argument("--pth_dirs", default=['NUDTMIRSDT_SCTransNet/SCTransNet_43.pth.tar'], type=list, help="checkpoint dir, default=None or ['NUDT-SIRST/ACM_400.pth.tar','NUAA-SIRST/ACM_400.pth.tar']") #['NUDTMIRSDT_ACM/ACM_30.pth.tar']
parser.add_argument("--dataset_dir", default='/home/pengshuang/Public/NUDT_MIRSDT/', type=str, help="train_dataset_dir") #' /home/pengshuang/Public/MWIRSTD/
parser.add_argument("--dataset_names", default=['NUDTMIRSDT'], type=list, 
                    help="dataset_name: 'NUAA-SIRST', 'NUDT-SIRST', 'IRSTD-1K', 'SIRST3', 'NUDT-SIRST-Sea', 'IRDST-real'")#, 
parser.add_argument("--img_norm_cfg", default=None, type=dict,
                    help="specific a img_norm_cfg, default=None (using img_norm_cfg values of each dataset)")

parser.add_argument("--save_img", default=True, type=bool, help="save image of or not")
parser.add_argument("--save_img_dir", type=str, default='./results/', help="path of saved image")
parser.add_argument("--save_log", type=str, default='./log/', help="path of saved .pth")
parser.add_argument("--threshold", type=float, default=0.5)



global opt
opt = parser.parse_args()
class ROCMetric():
    """Computes pixAcc and mIoU metric scores
    """
    def __init__(self, nclass, bins):  #bin的意义实际上是确定ROC曲线上的threshold取多少个离散值
        super(ROCMetric, self).__init__()
        self.nclass = nclass
        self.bins = bins
        self.tp_arr = np.zeros(self.bins+1)
        self.pos_arr = np.zeros(self.bins+1)
        self.fp_arr = np.zeros(self.bins+1)
        self.neg_arr = np.zeros(self.bins+1)
        self.class_pos=np.zeros(self.bins+1)
        # self.reset()

    def update(self, preds, labels):
        for iBin in range(self.bins+1):
            score_thresh = (iBin + 0.0) / self.bins
            # print(iBin, "-th, score_thresh: ", score_thresh)
            i_tp, i_pos, i_fp, i_neg,i_class_pos = cal_tp_pos_fp_neg(preds, labels, self.nclass,score_thresh)
            self.tp_arr[iBin]   += i_tp
            self.pos_arr[iBin]  += i_pos
            self.fp_arr[iBin]   += i_fp
            self.neg_arr[iBin]  += i_neg
            self.class_pos[iBin]+=i_class_pos

    def get(self):

        tp_rates    = self.tp_arr / (self.pos_arr + 0.001)
        fp_rates    = self.fp_arr / (self.neg_arr + 0.001)

        recall      = self.tp_arr / (self.pos_arr   + 0.001)
        precision   = self.tp_arr / (self.class_pos + 0.001)


        return tp_rates, fp_rates, recall, precision

    def reset(self):

        self.tp_arr   = np.zeros([11])
        self.pos_arr  = np.zeros([11])
        self.fp_arr   = np.zeros([11])
        self.neg_arr  = np.zeros([11])
        self.class_pos= np.zeros([11])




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
    class_pos= tp+fp

    return tp, pos, fp, neg, class_pos


class InferenceLoader(Dataset):
    def __init__(self, dataset_dir, train_dataset_name, test_dataset_name, img_norm_cfg=None,fold=0,nfolds=4, train=False,seed=2024):
        super(InferenceLoader).__init__()
        self.dataset_dir = dataset_dir #+ '/' + test_dataset_name
        self.dataset_name=test_dataset_name
        self.fold = fold
        #with open(self.dataset_dir+'/img_idx/test_' + test_dataset_name + '.txt', 'r') as f:
        # with open(f'/home/dww/OD/BasicIRSTD/val_fold{fold}.txt', 'w') as f:
        # kf = KFold(n_splits=nfolds,random_state=seed,shuffle=True)
        with open(self.dataset_dir +'test_' + test_dataset_name + '.txt', 'r') as f:
        # with open(f'/home/dww/OD/BasicIRSTD/train_fold{self.fold}.txt', 'w') as f:
            self.test_list = f.read().splitlines()
            '''begin'''
            # test_list = list(kf.split(self.test_list))[fold][0 if train else 1]
            # self.test_list=[self.test_list[i] for i in test_list]
            # print(len())
            #self.test_list = set(self.test_list[list(kf.split(self.test_list))[fold][0 if train else 1]])
            '''end'''
            #self.test_list = f.read().splitlines()
        if img_norm_cfg == None:
            self.img_norm_cfg = get_img_norm_cfg(train_dataset_name, dataset_dir)
        else:
            self.img_norm_cfg = img_norm_cfg
            
        
        self.img_transform = transforms.Compose([
            transforms.Resize((512, 512), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((512, 512), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])
        # pdb
    def __getitem__(self, idx):

        try:

            # file_name = self.train_list[idx]
            # img_path=file_name.replace(file_name.split("/")[0], '')
            # img_path=img_path.replace(img_path.split("/")[-1][-4:],'')
            # # img = Image.open((self.dataset_dir + '/images/' + self.train_list[idx] + '.jpg').replace('//','/')).convert('I')
            # # mask = Image.open((self.dataset_dir + '/masks/' + self.train_list[idx] + '.png').replace('//','/')).convert('L')
            # img = Image.open((self.dataset_dir + '/images' + img_path + '.bmp').replace('//','/')).convert('I')
            # mask = Image.open((self.dataset_dir + '/masks' + img_path + '.png').replace('//','/')).convert('L')
            # imag = np.array(img).astype(np.uint8)

            file_name = self.test_list[idx]
            img_path=file_name.replace(file_name.split("/")[0], '')
            img_path=img_path.replace(img_path.split("/")[-1][-4:],'')
            # img = Image.open((self.dataset_dir + '/images/' + self.train_list[idx] + '.jpg').replace('//','/')).convert('I')
            # mask = Image.open((self.dataset_dir + '/masks/' + self.train_list[idx] + '.png').replace('//','/')).convert('L')
            if self.dataset_name == 'IRDST':
                img = Image.open((self.dataset_dir + '/images' + img_path + '.bmp').replace('//','/')).convert('I')
            elif self.dataset_name=='MWIRSTD':
                img = Image.open((self.dataset_dir + '/images' + img_path + '.jpg').replace('//','/')).convert('I')
            else:
                img = Image.open((self.dataset_dir + '/images' + img_path + '.png').replace('//','/')).convert('I')
            # img = Image.open((self.dataset_dir + '/images' + img_path + '.bmp').replace('//','/')).convert('I')
            mask = Image.open((self.dataset_dir + '/masks' + img_path + '.png').replace('//','/')).convert('L')
            # img = Image.open((self.dataset_dir + '/images/' + self.test_list[idx] + '.png').replace('//','/')).convert('I')
            # #img_path=(self.dataset_dir + '/images/' + self.test_list[idx] + '.png').replace('//','/')
            # #pdb.set_trace()
            # mask = Image.open((self.dataset_dir + '/masks/' + self.test_list[idx] + '.png').replace('//','/')).convert('L')
            ###resize下
            # img = img.resize((512, 512))
            # mask = mask.resize((512, 512))
        except:
            img = Image.open((self.dataset_dir + '/images/' + self.test_list[idx] + '.bmp').replace('//','/')).convert('I')
            mask = Image.open((self.dataset_dir + '/masks/' + self.test_list[idx] + '.png').replace('//','/'))
            #img_path=(self.dataset_dir + '/images/' + self.test_list[idx] + '.png').replace('//','/')
        '''resize成 512'''    
        # img=img.resize((256,256), resample=Image.BILINEAR)
        # mask=mask.resize((256,256), resample=Image.NEAREST)
        # img, mask = self.img_transform(img), self.mask_transform(mask)
        '''resize成512 end'''
        img = Normalized(np.array(img, dtype=np.float32), self.img_norm_cfg)
        mask = np.array(mask, dtype=np.float32)  / 255.0
        if len(mask.shape) > 2:
            mask = mask[:,:,0]
        
        h, w = img.shape
        '''pad'''
        img = PadImg(img)
        mask = PadImg(mask)
        '''pad end'''
        # img, mask = self.img_transform(img), self.mask_transform(mask)
        
        img, mask = img[np.newaxis,:], mask[np.newaxis,:]
        
        img = torch.from_numpy(np.ascontiguousarray(img))
        mask = torch.from_numpy(np.ascontiguousarray(mask))
        return img, mask,[h,w], self.test_list[idx]
    def __len__(self):
        return len(self.test_list) 
from tqdm import tqdm
def test(pth_dir,best_metric): 
    test_set = InferenceLoader(opt.dataset_dir, opt.dataset_name, opt.dataset_name, img_norm_cfg=opt.img_norm_cfg)
    test_loader = DataLoader(dataset=test_set, num_workers=1, batch_size=1, shuffle=False)
    # pdb.set_trace()
    net = Net(model_name=opt.model_name, mode='test').cuda()
    net.load_state_dict(torch.load(pth_dir)['state_dict'])
    net.eval()
    
    eval_mIoU = mIoU() 
    eval_PD_FA = PD_FA()
    tta=True
    
    eROC  = ROCMetric(1, 100)
    for idx_iter, (img, gt_mask, size, img_dir) in enumerate(tqdm(test_loader)):
        # pdb.set_trace()
        img = Variable(img).cuda()
        pred = net.forward(img)
        pred=pred[:,:,:size[0],:size[1]]
        #pdb.set_trace()
        gt_mask = gt_mask[:,:,:size[0],:size[1]]
      
        eval_mIoU.update((pred>opt.threshold).cpu(), gt_mask)
       
        eval_PD_FA.update((pred[0,0,:,:]>opt.threshold).cpu(), gt_mask[0,0,:,:], size) 
        eROC.update(pred, gt_mask.cuda())  
        
        ### save img
        if opt.save_img == True:
            "resize 512*512"
            pred=F.interpolate(pred, size=(512,512), mode='nearest')
            '''end'''
            # img_save = transforms.ToPILImage()((pred[0,0,:,:]).cpu())
            binary_img = (pred[0, 0, :, :] > opt.threshold).cpu().float()
            img_save = transforms.ToPILImage()((binary_img).cpu())
            if not os.path.exists(opt.save_img_dir + opt.dataset_name + '/' + opt.model_name+'/'+img_dir[0].replace(img_dir[0].split('/')[-1],'')):
                os.makedirs(opt.save_img_dir + opt.dataset_name + '/' + opt.model_name+'/'+img_dir[0].replace(img_dir[0].split('/')[-1],''))
            img_save.save(opt.save_img_dir + opt.dataset_name + '/' + opt.model_name + '/' + img_dir[0])  
    
    results1 = eval_mIoU.get()
    results2 = eval_PD_FA.get()
    tp_rates,fp_rates,recall,precision=eROC.get()
    miou = results1[1]
    pd = results2[0]
    txt_name="txt/"+opt.dataset_name+"_"+opt.model_name+".txt"
    # pdb.set_trace()
    with open(txt_name, 'w') as file:
        # 将 tp_rates 写入第一行，以逗号分隔
        tp_rates_line = ",".join(map(str, tp_rates))
        file.write(tp_rates_line + "\n")
    
        # 将 fp_rates 写入第二行，以逗号分隔
        fp_rates_line = ",".join(map(str, fp_rates))
        file.write(fp_rates_line + "\n")

    metric = 0.5 * (miou + pd)
    if metric >best_metric:
        best_metric=metric 
    print("pixAcc, mIoU:\t" + str(results1))
    print("PD, FA:\t" + str(results2))
    print("metic:\t" + str(metric))
    print("best metic:\t" + str(best_metric))
    opt.f.write("pixAcc, mIoU:\t" + str(results1) + '\n')
    opt.f.write("PD, FA:\t" + str(results2) + '\n')
    opt.f.write("metic:\t" + str(metric) + '\n')
    opt.f.write("best_metic:\t" + str(best_metric) + '\n')

    return best_metric
from pathlib import Path
'''如果opt.pth_dirs 为0 就测试所有的值'''

if __name__ == '__main__':
    # pdb.set_trace()
    opt.f = open(opt.save_log +'/'+opt.model_names[0]+'_'+opt.dataset_names[0]+'_'+'test_512_512.txt','w')#'test_' + (time.ctime()).replace(' ', '_').replace(':', '_') + '.txt', 'w')
    best_metric=0
    if opt.pth_dirs == None:
        opt.save_img=False 
        folder_path='log/'+opt.dataset_names[0]+'_'+opt.model_names[0]
        opt.pth_dirs=[]
        # 遍历文件夹及其子文件夹
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.endswith('.pth.tar'):
                    # 构建完整路径并添加到列表中
                    full_path = os.path.join(root, file)
                    opt.pth_dirs.append(full_path)
        
        for model_name in opt.model_names:
            for dataset_name in opt.dataset_names:
                for pth_dir in opt.pth_dirs:
                    if dataset_name in pth_dir and model_name in pth_dir:
                        #pdb.set_trace()
                        opt.dataset_name = dataset_name
                        opt.model_name = model_name
                         #pth_dir.split('/')[0]
                        print(pth_dir)
                        opt.f.write(pth_dir)
                        print(opt.dataset_name)
                        opt.f.write(opt.dataset_name + '\n')
                        # opt.pth_dir = opt.save_log + pth_dir
                        best_metric=test(pth_dir, best_metric)
                        print('\n')
                        opt.f.write('\n')
        opt.f.close()
        
        # pdb.set_trace()         
    else:
        for model_name in opt.model_names:
            for dataset_name in opt.dataset_names:
                for pth_dir in opt.pth_dirs:
                    if dataset_name in pth_dir and model_name in pth_dir:
                        #pdb.set_trace()
                        opt.dataset_name = dataset_name
                        opt.model_name = model_name
                         #pth_dir.split('/')[0]
                        # pdb.set_trace()
                        print(pth_dir)
                        opt.f.write(pth_dir)
                        print(opt.dataset_name)
                        opt.f.write(opt.dataset_name + '\n')
                        pth_dir = opt.save_log + pth_dir
                        best_metric=test(pth_dir,best_metric)
                        print('\n')
                        opt.f.write('\n')
        opt.f.close()
        
