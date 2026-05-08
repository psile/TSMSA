# coding=utf-8
import sys
sys.path.append("/home/pengshuang/matlab/installdir/lib/python3.8/site-packages/")


import matlab
import matlab.engine as engine
import numpy as np 
import torch 
from tqdm import tqdm
import os 
import torch.utils.data as Data
import cv2
from argparse import ArgumentParser
from data2 import *
from method import *
import random

class Inference(Predict):
    """
    Single thread for matlab
    """
    def __init__(self,  name, dataset):
        super(Inference, self).__init__(name, dataset)
        """
        name: name of matlab function
        dataset: dataset for evaluation
        """
        super(Predict, self).__init__()
        self.save_result = True
        if self.save_result:
            try:
                os.makedirs(f"results/{self.dataset}_{name}")
            except:
                pass

    def __call__(self, img):
        img  = img[0, 0, ...].detach().numpy()
        img = np.uint8(img * 255)
        list_img = img.tolist()
        m_img = matlab.double(list_img)
        out = eval("%s" % self.fun_string)
        out = np.array(out, np.float32)
        out = np.nan_to_num(out)
        out = (out - out.min()) / (out.max() - out.min())
        out[out< np.max(out)*0.5] = 0
        out[out> np.max(out)*0.5] = 1
        if out.shape != img.shape:
            out = cv2.resize(out, img.shape)
        if self.save_result:
            img_save = out.copy()
            img_save = np.uint8(img_save * 255)
            
            
            if self.index <=148:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/2/{self.index-1}.bmp", img_save)
            elif self.index>148 and self.index <=215:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/4/{self.index-1-148}.bmp", img_save)
            elif self.index>215 and self.index <=297:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/6/{self.index-1-215}.bmp", img_save)
            elif self.index>297 and self.index <=1337:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/8/{self.index-1-297}.bmp", img_save)
            elif self.index>1337 and self.index <=1564:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/10/{self.index-1-1337}.bmp", img_save)
            elif self.index>1564 and self.index <=1872:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/12/{self.index-1-1564}.bmp", img_save)
            elif self.index>1872 and self.index <=1977:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/14/{self.index-1-1872}.bmp", img_save)
            elif self.index>1977 and self.index <=2115:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/16/{self.index-1-1977}.bmp", img_save)
            elif self.index>2115 and self.index <=2236:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/18/{self.index-1-2115}.bmp", img_save)
            elif self.index>2236 and self.index <=2293:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/20/{self.index-1-2236}.bmp", img_save)
            elif self.index>2293 and self.index <=2796:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/22/{self.index-1-2293}.bmp", img_save)
            elif self.index>2796 and self.index <=3003:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/24/{self.index-1-2796}.bmp", img_save)
            elif self.index>3003 and self.index <=3422:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/26/{self.index-1-3003}.bmp", img_save)
            elif self.index>3422 and self.index <=3773:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/28/{self.index-1-3422}.bmp", img_save)
            elif self.index>3773 and self.index <=3840:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/30/{self.index-1-3773}.bmp", img_save)
            elif self.index>3840 and self.index <=4340:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/32/{self.index-1-3840}.bmp", img_save)
            elif self.index>4340 and self.index <=4484:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/34/{self.index-1-4340}.bmp", img_save)
            elif self.index>4484 and self.index <=4532:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/36/{self.index-1-4484}.bmp", img_save)
            elif self.index>4532 and self.index <=5571:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/38/{self.index-1-4532}.bmp", img_save)
            elif self.index>5571 and self.index <=5963:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/40/{self.index-1-5571}.bmp", img_save)
            elif self.index>5963 and self.index <=6024:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/42/{self.index-1-5963}.bmp", img_save)
            elif self.index>6024 and self.index <=7523:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/44/{self.index-1-6024}.bmp", img_save)
            elif self.index>7523 and self.index <=7668:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/46/{self.index-1-7523}.bmp", img_save)
            elif self.index>7668 and self.index <=8134:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/48/{self.index-1-7668}.bmp", img_save)
            elif self.index>8134 and self.index <=8634:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/50/{self.index-1-8134}.bmp", img_save)
            elif self.index>8634 and self.index <=9236:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/52/{self.index-1-8634}.bmp", img_save)
            elif self.index>9236 and self.index <=10679:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/56/{self.index-1-9236}.bmp", img_save)
            elif self.index>10679 and self.index <=10764:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/58/{self.index-1-10679}.bmp", img_save)
            elif self.index>10764 and self.index <=10824:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/62/{self.index-1-10679}.bmp", img_save)
            elif self.index>10824 and self.index <=11187:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/64/{self.index-1-10824}.bmp", img_save)
            elif self.index>11187 and self.index <=11317:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/66/{self.index-1-11187}.bmp", img_save)
            elif self.index>11317 and self.index <=12292:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/68/{self.index-1-11317}.bmp", img_save)
            elif self.index>12292 and self.index <=13248:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/70/{self.index-1-12292}.bmp", img_save)
            elif self.index>13248 and self.index <=14217:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/72/{self.index-1-13248}.bmp", img_save)
            elif self.index>14217 and self.index <=15177:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/74/{self.index-1-14217}.bmp", img_save)
            elif self.index>15177 and self.index <=15411:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/76/{self.index-1-15177}.bmp", img_save)
            elif self.index>15411 and self.index <=15791:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/80/{self.index-1-15411}.bmp", img_save)
            elif self.index>15791 and self.index <=15971:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/82/{self.index-1-15791}.bmp", img_save)
            elif self.index>15971 and self.index <=16073:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/84/{self.index-1-15971}.bmp", img_save)
            elif self.index>16073 and self.index <=16107:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/86/{self.index-1-16073}.bmp", img_save)
            elif self.index>16107 and self.index <=16178:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/88/{self.index-1-16107}.bmp", img_save)
            elif self.index>16178 and self.index <=16508:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/90/{self.index-1-16178}.bmp", img_save)
            else:
                cv2.imwrite(f"results/{self.dataset}_{self.name}/92/{self.index-1-16508}.bmp", img_save)
            self.index += 1
    

class InferMultiThread(MultiThread):
    def __init__(self, name, dataloader):
        super().__init__(name, dataloader)
        self.model = Inference(name, dataloader.dataset.name)
    
    def run(self):
        for data, _ in tqdm(self.data_loader):
            _ = self.model(data)

def parse_args():
    #
    # Setting parameters
    #
    parser = ArgumentParser(description='Evaluation of Matlab methods')
    #
    # Dataset parameters
    #
    parser.add_argument('--base-size', type=int, default=256, help='base size of images')
    parser.add_argument('--dataset', type=str, default='irdst', help='choose datasets')

    parser.add_argument('--irdst-dir', type=str, default=r'/home/public/IRDST/images',
                        help='dir of dataset')

    parser.add_argument('--daub-dir', type=str, default=r'/home/public/DAUB/images/test',
                        help='dir of dataset')
    parser.add_argument('--sirstaug-dir', type=str, default=r'dataset\sirst_aug',
                        help='dir of dataset')
    parser.add_argument('--mdfa-dir', type=str, default=r'dataset\MDvsFA_cGAN\data',
                        help='dir of dataset')
    parser.add_argument('--irstd-dir', type=str, default=r'dataset\IRSTD-1k',
                        help='dir of dataset')
    parser.add_argument('--nuaa-dir', type=str, default=r'dataset\NUAA-SIRST',
                        help='dir of dataset')
    args = parser.parse_args()
    return args



if __name__ == "__main__":
    args = parse_args()
    random.seed(1024)
    np.random.seed(1024)
    torch.manual_seed(1024)
    # set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # define dataset
    if args.dataset == 'sirstaug':
        dataset = SirstAugDataset(base_dir=args.sirstaug_dir, mode='test')
    elif args.dataset == 'mdfa':
        dataset = MDFADataset(base_dir=args.mdfa_dir, mode='test', base_size=args.base_size)
    elif args.dataset == 'merged':
        dataset = MergedDataset(mdfa_base_dir=args.mdfa_dir,
                                sirstaug_base_dir=args.sirstaug_dir,
                                mode='test', base_size=args.base_size)
    elif args.dataset == 'irstd':
        dataset = IRSTDDataset(base_dir=args.irstd_dir, mode='test')
    elif args.dataset == 'nuaa':
        dataset = NUAADataset(base_dir=args.nuaa_dir,mode='test')
    elif args.dataset == 'daub':
        dataset = DAUBDataset(base_dir=args.daub_dir,mode='test')
    elif args.dataset == 'irdst':
        dataset = IRDSTDataset(base_dir=args.irdst_dir,mode='test')
    else:
        raise NotImplementedError
    data_loader = Data.DataLoader(dataset, batch_size=1, shuffle=False)
    methods = os.listdir("detector")
    print(methods)
    # methods = ['ILCM', 'MAXMEAN', 'MSLoG', 'MSPCM']
    methods = ['TopHat']
    # ['ADDGD', 'ADMD', 'HBMLCM', 'ILCM', 'LEF', 'LIG', 'MAXMEAN', 'MSAAGD', 'MSLoG', 'MSPCM', 'PSTNN', 'RLCM', 'TLLCM', 'TopHat', 'var_diff', 'WSLCM']
    threads = [InferMultiThread(name, data_loader) for name in methods]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()