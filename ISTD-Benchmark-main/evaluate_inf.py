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
from data import *
from method import *
from data import NUDTMWIRSDTDataset, MWIRSTDDataset
import random


import numpy as np
import torch
from skimage import measure
       
class mIoU():
    
    def __init__(self):
        super(mIoU, self).__init__()
        self.reset()

    def update(self, preds, labels):
        # print('come_ininin')

        correct, labeled = batch_pix_accuracy(preds, labels)
        inter, union = batch_intersection_union(preds, labels)
        self.total_correct += correct
        self.total_label += labeled
        self.total_inter += inter
        self.total_union += union

    def get(self):
        pixAcc = 1.0 * self.total_correct / (np.spacing(1) + self.total_label)
        IoU = 1.0 * self.total_inter / (np.spacing(1) + self.total_union)
        mIoU = IoU.mean()
        return float(pixAcc), mIoU

    def reset(self):
        self.total_inter = 0
        self.total_union = 0
        self.total_correct = 0
        self.total_label = 0

class PD_FA():
    def __init__(self,):
        super(PD_FA, self).__init__()
        self.image_area_total = []
        self.image_area_match = []
        self.dismatch_pixel = 0
        self.all_pixel = 0
        self.PD = 0
        self.target= 0
    def update(self, preds, labels, size):
        predits  = np.array((preds).cpu()).astype('int64')
        labelss = np.array((labels).cpu()).astype('int64') 

        image = measure.label(predits, connectivity=2)
        coord_image = measure.regionprops(image)
        label = measure.label(labelss , connectivity=2)
        coord_label = measure.regionprops(label)

        self.target    += len(coord_label)
        self.image_area_total = []
        self.distance_match   = []
        self.dismatch         = []

        for K in range(len(coord_image)):
            area_image = np.array(coord_image[K].area)
            self.image_area_total.append(area_image)

        true_img = np.zeros(predits.shape)
        for i in range(len(coord_label)):
            centroid_label = np.array(list(coord_label[i].centroid))
            for m in range(len(coord_image)):
                centroid_image = np.array(list(coord_image[m].centroid))
                distance = np.linalg.norm(centroid_image - centroid_label)
                area_image = np.array(coord_image[m].area)
                if distance < 3:
                    self.distance_match.append(distance)
                    true_img[coord_image[m].coords[:,0], coord_image[m].coords[:,1]] = 1
                    del coord_image[m]
                    break

        self.dismatch_pixel += (predits - true_img).sum()
        self.all_pixel +=size[0]*size[1]
        self.PD +=len(self.distance_match)

    def get(self):
        try:
            Final_FA =  self.dismatch_pixel / self.all_pixel
            Final_PD =  self.PD /self.target
        except:
            pdb.set_trace()
        return Final_PD, float(Final_FA.cpu().detach().numpy())

    def reset(self):
        self.FA  = np.zeros([self.bins+1])
        self.PD  = np.zeros([self.bins+1])

def batch_pix_accuracy(output, target):   
    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")
    # pdb.set_trace()
    assert output.shape == target.shape, "Predict and Label Shape Don't Match"
    predict = (output > 0).float()
    pixel_labeled = (target > 0).float().sum()
    pixel_correct = (((predict == target).float())*((target > 0)).float()).sum()
    assert pixel_correct <= pixel_labeled, "Correct area should be smaller than Labeled"
    return pixel_correct, pixel_labeled

def batch_intersection_union(output, target):
    mini = 1
    maxi = 1
    nbins = 1
    predict = (output > 0).float()
    if len(target.shape) == 3:
        target = np.expand_dims(target.float(), axis=1)
    elif len(target.shape) == 4:
        target = target.float()
    else:
        raise ValueError("Unknown target dimension")
    intersection = predict * ((predict == target).float())

    area_inter, _  = np.histogram(intersection.cpu(), bins=nbins, range=(mini, maxi))
    area_pred,  _  = np.histogram(predict.cpu(), bins=nbins, range=(mini, maxi))
    area_lab,   _  = np.histogram(target.cpu(), bins=nbins, range=(mini, maxi))
    area_union     = area_pred + area_lab - area_inter

    assert (area_inter <= area_union).all(), \
        "Error: Intersection area should be smaller than Union area"
    return area_inter, area_union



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
        self.eval_mIoU = mIoU() 
        self.eval_PD_FA = PD_FA()
        self.name=dataset+'/'+name
        if self.save_result:
            try:
                os.makedirs(f"results/{self.dataset}_{name}")
            except:
                pass
    # def get_name(self,):
    #     return
    def __call__(self, img,mask,seq_num,img_num):
        img  = img[0, 0, ...].detach().numpy()
        img = np.uint8(img * 255)
        list_img = img.tolist()
        m_img = matlab.double(list_img)
        out = eval("%s" % self.fun_string)
        out = np.array(out, np.float32)
        out = np.nan_to_num(out)
        out = (out - out.min()) / (out.max() - out.min())
        # pdb.set_trace()
        out[out<=np.max(out)*0.5] = 0
        out[out> np.max(out)*0.5] = 1
        
        # if out.shape != img.shape:
        #     out = cv2.resize(out, img.shape,interpolation=cv2.INTER_NEAREST)
        # s
        '''进行更新评价指标'''
        # pdb.set_trace()
        self.eval_mIoU.update(torch.tensor(out).unsqueeze(0).unsqueeze(0), mask)
       
        self.eval_PD_FA.update(torch.tensor(out), mask[0,0,:,:], torch.tensor(img.shape))    
        # 
        # results1 = eval_mIoU.get()
        # results2 = eval_PD_FA.get()
        # print("pixAcc, mIoU:\t" + str(results1))
        # print("PD, FA:\t" + str(results2)) 


        if self.save_result:
            img_save = out.copy()
            img_save = np.uint8(img_save * 255)
            # pdb.set_trace()
            # print(img_num)
            if not os.path.exists(f"results/{self.dataset}_{self.name}/{seq_num[0]}/"):
                os.makedirs(f"results/{self.dataset}_{self.name}/{seq_num[0]}/")
            cv2.imwrite(f"results/{self.dataset}_{self.name}/{seq_num[0]}/{img_num[0]}.bmp", img_save)
            # if self.index <=399:
            #     if not os.path.exists(f"results/{self.dataset}_{self.name}/data6/"):
            #         os.makedirs(f"results/{self.dataset}_{self.name}/data6/")
            #     cv2.imwrite(f"results/{self.dataset}_{self.name}/data6/{self.index-1}.bmp", img_save)
            # elif self.index>399 and self.index <=1144:
            #     if not os.path.exists(f"results/{self.dataset}_{self.name}/data6/"):
            #         os.makedirs(f"results/{self.dataset}_{self.name}/data6/")
            #     cv2.imwrite(f"results/{self.dataset}_{self.name}/data11/{self.index-1-399}.bmp", img_save)
            # elif self.index>1144 and self.index <=2644:
            #     if not os.path.exists(f"results/{self.dataset}_{self.name}/data12/"):
            #         os.makedirs(f"results/{self.dataset}_{self.name}/data12/")
            #     cv2.imwrite(f"results/{self.dataset}_{self.name}/data12/{self.index-1-1144}.bmp", img_save)
            # elif self.index>2644 and self.index <=3395:
            #     if not os.path.exists(f"results/{self.dataset}_{self.name}/data15/"):
            #         os.makedirs(f"results/{self.dataset}_{self.name}/data15/")
            #     cv2.imwrite(f"results/{self.dataset}_{self.name}/data15/{self.index-1-2644}.bmp", img_save)
            # elif self.index>3395 and self.index <=3895:
            #     if not os.path.exists(f"results/{self.dataset}_{self.name}/data18/"):
            #         os.makedirs(f"results/{self.dataset}_{self.name}/data18/")
            #     cv2.imwrite(f"results/{self.dataset}_{self.name}/data18/{self.index-1-3395}.bmp", img_save)
            # elif self.index>3895 and self.index <=4295:
            #     if not os.path.exists(f"results/{self.dataset}_{self.name}/data20/"):
            #         os.makedirs(f"results/{self.dataset}_{self.name}/data20/")

            #     cv2.imwrite(f"results/{self.dataset}_{self.name}/data20/{self.index-1-3895}.bmp", img_save)
            # else:
            #     if not os.path.exists(f"results/{self.dataset}_{self.name}/data21/"):
            #         os.makedirs(f"results/{self.dataset}_{self.name}/data21/")
            #     cv2.imwrite(f"results/{self.dataset}_{self.name}/data21/{self.index-1-4295}.bmp", img_save)
            # self.index += 1
        
    

class InferMultiThread(MultiThread):
    def __init__(self, name, dataloader):
        super().__init__(name, dataloader)
        self.model = Inference(name, dataloader.dataset.name)
        
    def run(self):
        for data, mask,seq_num, img_num in tqdm(self.data_loader):
            _ = self.model(data,mask,seq_num,img_num)

def parse_args():
    #
    # Setting parameters
    #
    parser = ArgumentParser(description='Evaluation of Matlab methods')
    #
    # Dataset parameters
    #
    parser.add_argument('--base-size', type=int, default=256, help='base size of images')
    parser.add_argument('--dataset', type=str, default='nudtmirsdt', help='choose datasets') #mwirstd nudtmirsdt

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
    parser.add_argument('--mwirstd-dir', type=str, default=r'/home/pengshuang/Public/MWIRSTD/',
                        help='dir of dataset')
    parser.add_argument('--nudtmirsdt-dir', type=str, default=r'/home/pengshuang/Public/NUDT_MIRSDT/',
                        help='dir of dataset')
    args = parser.parse_args()
    return args

import pdb

if __name__ == "__main__":
    args = parse_args()
    random.seed(1024)
    np.random.seed(1024)
    torch.manual_seed(1024)
    # set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # define dataset
    # pdb.set_trace()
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
    elif args.dataset =='mwirstd':
        dataset=MWIRSTDDataset(base_dir=args.mwirstd_dir,mode='test') 
    elif args.dataset=='nudtmirsdt':
        dataset=NUDTMWIRSDTDataset(base_dir=args.nudtmirsdt_dir,mode='test')
    elif args.dataset == 'irdst':
        dataset = IRDSTDataset(base_dir=args.daub_dir,mode='test')

    else:
        raise NotImplementedError
    data_loader = Data.DataLoader(dataset, batch_size=1, shuffle=False)
    methods = os.listdir("/home/pengshuang/detect/Light-Segmentation//ISTD-Benchmark-main/detector")
    print(methods)
    # methods = ['ILCM', 'MAXMEAN', 'MSLoG', 'MSPCM'] #['ADDGD', 'ADMD', 'HBMLCM', 'ILCM', 'LEF', 'LIG', 'MAXMEAN', 'MSAAGD', 'MSLoG', 'MSPCM', 'PSTNN', 'RLCM', 'TLLCM', 'TopHat', 'var_diff', 'WSLCM']
    #methods = ['MAXMEAN','TopHat','RLCM','HBMLCM','PSTNN','WSLCM'] #'MAXMEAN','TopHat','RLCM','HBMLCM','PSTNN','WSLCM'   #'PSTNN','WSLCM','RLCM'
    # pdb.set_trace()
    methods=[ 'ADDGD', 'ADMD', 'var_diff', 'LEF', 'LIG', 'MSAAGD', 'MSLoG', 'MSPCM', 'TLLCM'] #'ADDGD', 'ADMD',  ,  'var_diff'  , 'LEF', 'LIG', 'MSAAGD', 'MSLoG', 'MSPCM',   'TLLCM'          #'ILCM'
    threads = [InferMultiThread(name, data_loader) for name in methods]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for i in range(0,len(methods)):
        name=threads[i].model.name
        results1 = threads[i].model.eval_mIoU.get()
        results2 = threads[i].model.eval_PD_FA.get()
        print(name+'\n')
        print("pixAcc, mIoU:\t" + str(results1))
        print("PD, FA:\t" + str(results2)) 