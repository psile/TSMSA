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
# from ASF_models.model  import  Network
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
parser = argparse.ArgumentParser(description="PyTorch BasicIRSTD train")


#NUDTMIRSDT_proposed_triple/proposed_triple_80.pth.tar   ['MWIRSTD_proposed_triple/proposed_triple_100.pth.tar']
parser.add_argument("--model_names", default=['proposed_triple'], type=list, 
                    help="model_name: 'ACM', 'ALCNet', 'DNANet', 'ISNet', 'UIUNet', 'RDIAN', 'ISTDU-Net', 'U-Net', 'RISTDnet'")#['ACM', 'ALCNet','DNANet', 'ISNet', 'RDIAN', 'ISTDU-Net']
parser.add_argument("--pth_dirs", default=['NUDTMIRSDT_proposed_triple/proposed_triple_80.pth.tar'], type=list, help="checkpoint dir, default=None or ['NUDT-SIRST/ACM_400.pth.tar','NUAA-SIRST/ACM_400.pth.tar']")
parser.add_argument("--dataset_dir", default='/home/pengshuang/Public/NUDT_MIRSDT/', type=str, help="train_dataset_dir") #' /home/pengshuang/Public/MWIRSTD/  /home/pengshuang/Public/NUDT_MIRSDT/
parser.add_argument("--dataset_names", default=['NUDTMIRSDT'], type=list, 
                    help="dataset_name: 'NUAA-SIRST', 'NUDT-SIRST', 'IRSTD-1K', 'SIRST3', 'NUDT-SIRST-Sea', 'IRDST-real'")#,  MWIRDST  NUDTMIRSDT
parser.add_argument("--img_norm_cfg", default=None, type=dict,
                    help="specific a img_norm_cfg, default=None (using img_norm_cfg values of each dataset)")
parser.add_argument("--seed", type=int, default=42, help="Threshold for test")
parser.add_argument("--save_img", default=True, type=bool, help="save image of or not")
parser.add_argument("--save_img_dir", type=str, default='./results/', help="path of saved image")
parser.add_argument("--save_log", type=str, default='./log/', help="path of saved .pth")
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--val_annotation_path", default='test_NUDTMIRSDT.txt', type=str, help="train_dataset_dir") #test_NUDTMIRSDT.txt  test_MWIRSTD.txt
parser.add_argument("--threads", type=int, default=1, help="Number of threads for data loader to use")
global optr
opt = parser.parse_args()

seed_pytorch(opt.seed)
miou = 0
pd = 0
metric = 0
best_metric = 0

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

class seqDatasetval(Dataset):
    def __init__(self, dataset_dir,dataset_txt, image_size, num_frame=5 ,type='train',img_norm_cfg=None,train_dataset_name='MWIRSTD'):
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
                # self.anno_idx.append(np.array([np.array(list(map(int,box.split(',')))) for box in line[1:]]))
        if img_norm_cfg == None:
            '''resize到512'''
            self.img_norm_cfg = get_img_norm_cfg(train_dataset_name, dataset_dir) 
        else:
            self.img_norm_cfg = img_norm_cfg
        # images,masks=self.get_data(0)
        # for i in range(1053):
            #images, masks = self.get_data(0)
        # pdb.set_trace()
    def __len__(self):
        return self.length
    
    def __getitem__(self, index):
        images, masks,[h,w],file_name, mask_origin = self.get_data(index)
       
        #images = np.transpose(images,(3, 0, 1, 2)) #preprocess(

        # if len(box) != 0:
        #     box[:, 2:4] = box[:, 2:4] - box[:, 0:2]
        #     box[:, 0:2] = box[:, 0:2] + ( box[:, 2:4] / 2 )
        return images, masks,[h,w],file_name,mask_origin
    
    def get_data(self, index):
        image_data = []
        mask_data=[]
        h, w = self.image_size[0], self.image_size[1]
        # print("宽高")
        # print(h,w)
        file_name = self.img_idx[index]
        # seq_num=file_name.split("-")[0]
        # image_id =file_name.split("-")[1]
        # image_path=os.path.join(self.dataset_path,seq_num)
        
        image_id = int(file_name.split("/")[-1][:-4])
        image_path = file_name.replace(file_name.split("/")[-1], '')
        mask_path=image_path.replace(image_path.split("/")[0], 'masks')
        image_dir=os.path.join(self.dataset_path,image_path)
        mask_dir=os.path.join(self.dataset_path,mask_path)
        # pdb.set_trace()
        '''mask origin'''
        mask_origin=Image.open(mask_dir +'%d.png' % max(image_id, 0))#.resize((512,512), resample=Image.NEAREST)
        mask_origin = np.array(mask_origin, dtype=np.float32)  / 255.0
        mask_origin=torch.from_numpy(np.ascontiguousarray(mask_origin))
        if len(mask_origin.shape) > 2:
                mask_origin = mask_origin[:,:,0]
        mask_origin=mask_origin.unsqueeze(0)
        '''end'''
        for id in range(0, self.num_frame):

            try:
                img = Image.open(image_dir +'%d.bmp' % max(image_id - id, 0)).convert('I').resize((512,512), resample=Image.BILINEAR)
            except:
                try:
                   img = Image.open(image_dir +'%d.jpg' % max(image_id - id, 0)).convert('I').resize((512,512), resample=Image.BILINEAR)
                except:
                    # print('img_pth',img_pth)
                    # pdb.set_trace()
                    img = Image.open(image_dir +'%d.png' % max(image_id - id, 0)).convert('I').resize((512,512), resample=Image.BILINEAR)
            
            mask=Image.open(mask_dir +'%d.png' % max(image_id - id, 0)).resize((512,512), resample=Image.NEAREST)
            


            # (h,w)=mask.size
            # pdb.set_trace()
            img = Normalized(np.array(img, dtype=np.float32), self.img_norm_cfg)
            # print("填充前",img.shape)
            mask = np.array(mask, dtype=np.float32)  / 255.0
            if len(mask.shape) > 2:
                mask = mask[:,:,0]
            img = PadImg(img)
            # print("填充后",img.shape)
            mask = PadImg(mask)
            #数据增强
            # img_patch, mask_patch = random_crop(img, mask, self.patch_size, pos_prob=0.5) 
            # img_patch, mask_patch = self.tranform(img_patch, mask_patch)如何同时旋转，同时裁剪
            img_patch, mask_patch = img, mask
            # img_patch, mask_patch = img_patch[np.newaxis,:], mask_patch[np.newaxis,:]
            img_patch = torch.from_numpy(np.ascontiguousarray(img_patch))
            mask_patch = torch.from_numpy(np.ascontiguousarray(mask_patch))
            image_data.append(img_patch)
            mask_data.append(mask_patch)


        # pdb.set_trace()    
        image_data=image_data[::-1]       
        mask_data=mask_data[::-1] 
        image_data=torch.stack(image_data)
        mask_data=torch.stack(mask_data)
        # pdb.set_trace()
        # image_data = np.array(image_data[::-1]) # 关键帧在后 # [5,w,h,3]
        # mask_data = np.array(mask_data[::-1]) # [:,5]
        if self.aug is True:
            # image_data, label_data[:,:4] = augmentation(image_data,label_data[:,:4],h,w)
            pass
        return image_data, mask_data,[h,w],file_name, mask_origin
            

from tqdm import tqdm
def test(save_pth,best_metric):
    
    val_annotation_path = opt.val_annotation_path#'test_MWIRSTD.txt'
    dataset_dir=opt.dataset_dir#"/home/pengshuang/Public/MWIRSTD/"
    input_shape=[512,512]
    # test_set = TestSetLoader(opt.dataset_dir, opt.dataset_name, opt.dataset_name, img_norm_cfg=opt.img_norm_cfg)
    # test_loader = DataLoader(dataset=test_set, num_workers=1, batch_size=1, shuffle=False)
    test_set = seqDatasetval(dataset_dir,val_annotation_path, input_shape, 5, 'val',train_dataset_name=opt.dataset_name)
    test_loader = DataLoader(dataset=test_set, num_workers=opt.threads, batch_size=1, shuffle=False)
    # net = Network().cuda()#Net(model_name=opt.model_name, mode='test').cuda()
    net = Net(model_name=opt.model_name, mode='test').cuda()
    # net = torch.nn.DataParallel(net,device_ids=[0,1]).cuda()
    ckpt = torch.load(save_pth)
    net.load_state_dict(ckpt['state_dict'])
    net.eval()
    
    eval_mIoU = mIoU() 
    eval_PD_FA = PD_FA()
    eROC  = ROCMetric(1, 100)
    seq_filter=["sequence119"] #,"sequence47","sequence56","sequence76","sequence59","sequence101","sequence105","sequence119"
    with torch.no_grad():
        for idx_iter, (img, gt_mask, size,img_dir, mask_origin) in enumerate(tqdm(test_loader)):
            seq_num=img_dir[0].split("/")[1]
            if seq_num in seq_filter:
                print("begin test seq_num_{}".format(seq_num))
                
        
                # pdb.set_trace()
                
                '''mask origin'''  #origin shape 需要这个代码
                gt_mask=mask_origin

                ''' end'''
                
                
                img = Variable(img).cuda()
                #img=img.repeat(1,3,1,1)
                pred = net.forward(img)
                pred = pred[:,:,:size[0],:size[1]]
                # pdb.set_trace()
                
                '''pred reshape''' #origin shape 需要这个代码
                _,_,h,w=gt_mask.shape
                size=(torch.tensor(h),torch.tensor(w))
                pred=F.interpolate(pred, size=size, mode='nearest')
                # pred=pred.reshape()
                '''end'''
                
                # pdb.set_trace()
                gt_mask=(gt_mask[:,-1]).unsqueeze(1)#.cuda()
                gt_mask = gt_mask[:,:,:size[0],:size[1]]
                # pdb.set_trace()
                eval_mIoU.update((pred>opt.threshold).cpu(), gt_mask)
                eval_PD_FA.update((pred[0,0,:,:]>opt.threshold).cpu(), gt_mask[0,0,:,:], size) 
                # eROC.update(pred, gt_mask.cuda())
                # if opt.save_img == True:
                #     binary_img = (pred[0, 0, :, :] > opt.threshold).cpu().float() #* 255
                #     img_save = transforms.ToPILImage()((binary_img).cpu())
                #     if not os.path.exists(opt.save_img_dir + opt.dataset_name + '/' + opt.model_name+'/'+img_dir[0].replace(img_dir[0].split('/')[-1],'')):
                #         os.makedirs(opt.save_img_dir + opt.dataset_name + '/' + opt.model_name+'/'+img_dir[0].replace(img_dir[0].split('/')[-1],''))
                #     img_save.save(opt.save_img_dir + opt.dataset_name + '/' + opt.model_name + '/' + img_dir[0])      
    
    results1 = eval_mIoU.get()
    results2 = eval_PD_FA.get()
    miou = results1[1]
    pd = results2[0]
    tp_rates,fp_rates,recall,precision=eROC.get()
    txt_name="txt/"+opt.dataset_name+"_"+opt.model_name+".txt"
    # pdb.set_trace()
    # with open(txt_name, 'w') as file:
    #     # 将 tp_rates 写入第一行，以逗号分隔
    #     tp_rates_line = ",".join(map(str, tp_rates))
    #     file.write(tp_rates_line + "\n")
    
    #     # 将 fp_rates 写入第二行，以逗号分隔
    #     fp_rates_line = ",".join(map(str, fp_rates))
    #     file.write(fp_rates_line + "\n")
    metric = 0.5 * (miou + pd)
    if metric >best_metric:
        best_metric=metric 
    print("pixAcc, mIoU:\t" + str(results1))
    print("PD, FA:\t" + str(results2))
    print("metic:\t" + str(metric))
    print("best metic:\t" + str(best_metric))
    # opt.f.write("pixAcc, mIoU:\t" + str(results1) + '\n')
    # opt.f.write("PD, FA:\t" + str(results2) + '\n')
    # opt.f.write("metic:\t" + str(metric) + '\n')
    # opt.f.write("best_metic:\t" + str(best_metric) + '\n')
    return best_metric
def save_checkpoint(state, save_path):
    if not os.path.exists(os.path.dirname(save_path)):
        os.makedirs(os.path.dirname(save_path))
    torch.save(state, save_path)
    return save_path

if __name__ == '__main__':
    #save_pth='/home/pengshuang/detect/Light-Segmentation/log/NUDTMIRSDT_proposed_triple/proposed_triple_80.pth.tar'
    # save_pth='/home/pengshuang/detect/Light-Segmentation/log/MWIRSTD_proposed_triple_20241218/proposed_triple_80.pth.tar'
    # best_metric=0
    # for dataset_name in opt.dataset_names:
    #     opt.dataset_name = dataset_name
    #     for model_name in opt.model_names:
    #         opt.model_name = model_name
    #         test(save_pth,best_metric)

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
                        # pdb.set_trace()
                        opt.dataset_name = dataset_name
                        opt.model_name = model_name
                         #pth_dir.split('/')[0]
                        print(pth_dir)
                        opt.f.write(pth_dir)
                        print(opt.dataset_name)
                        opt.f.write(opt.dataset_name + '\n')
                        pth_dir = opt.save_log + pth_dir
                        best_metric=test(pth_dir,best_metric)
                        print('\n')
                        opt.f.write('\n')
        opt.f.close()
