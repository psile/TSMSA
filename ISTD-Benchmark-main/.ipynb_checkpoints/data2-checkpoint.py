import torch.utils.data as Data
import torchvision.transforms as transforms

from PIL import Image
import os
import os.path as osp

__all__ = ['SirstAugDataset', 'MDFADataset', 'MergedDataset', 'IRSTDDataset','NUAADataset','DAUBDataset','IRDSTDataset']


class MergedDataset(Data.Dataset):
    def __init__(self, mdfa_base_dir='../data/MDFA', sirstaug_base_dir='../data/sirst_aug', mode='train', base_size=256):
        assert mode in ['train', 'test']

        self.sirstaug = SirstAugDataset(base_dir=sirstaug_base_dir, mode=mode)
        self.mdfa = MDFADataset(base_dir=mdfa_base_dir, mode=mode, base_size=base_size)

    def __getitem__(self, i):
        if i < self.mdfa.__len__():
            return self.mdfa.__getitem__(i)
        else:
            inx = i - self.mdfa.__len__()
            return self.sirstaug.__getitem__(inx)

    def __len__(self):
        return self.sirstaug.__len__() + self.mdfa.__len__()

    @property
    def name(self):
        return 'merged'
    

class MDFADataset(Data.Dataset):
    def __init__(self, base_dir='../data/MDFA', mode='train', base_size=256):
        assert mode in ['train', 'test']

        self.mode = mode
        if mode == 'train':
            self.img_dir = osp.join(base_dir, 'training')
            self.mask_dir = osp.join(base_dir, 'training')
        elif mode == 'test':
            self.img_dir = osp.join(base_dir, 'test_org')
            self.mask_dir = osp.join(base_dir, 'test_gt')
        else:
            raise NotImplementedError

        self.img_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])

    def __getitem__(self, i):
        if self.mode == 'train':
            img_path = osp.join(self.img_dir, '%06d_1.png' % i)
            mask_path = osp.join(self.mask_dir, '%06d_2.png' % i)
        elif self.mode == 'test':
            img_path = osp.join(self.img_dir, '%05d.png' % i)
            mask_path = osp.join(self.mask_dir, '%05d.png' % i)
        else:
            raise NotImplementedError

        img = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')

        img, mask = self.img_transform(img), self.mask_transform(mask)
        return img, mask

    def __len__(self):
        if self.mode == 'train':
            return 9978
        elif self.mode == 'test':
            return 100
        else:
            raise NotImplementedError
        
    @property
    def name(self):
        return 'mdfa'

class SirstAugDataset(Data.Dataset):
    def __init__(self, base_dir='../data/sirst_aug', mode='train', base_size=256):
        assert mode in ['train', 'test']

        if mode == 'train':
            self.data_dir = osp.join(base_dir, 'trainval')
        elif mode == 'test':
            self.data_dir = osp.join(base_dir, 'test')
        else:
            raise NotImplementedError

        self.names = []
        for filename in os.listdir(osp.join(self.data_dir, 'images')):
            if filename.endswith('png'):
                self.names.append(filename)

        self.img_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])


    def __getitem__(self, i):
        name = self.names[i]
        img_path = osp.join(self.data_dir, 'images', name)
        label_path = osp.join(self.data_dir, 'masks', name)

        img = Image.open(img_path).convert('L')
        mask = Image.open(label_path).convert('L')

        img, mask = self.img_transform(img), self.mask_transform(mask)
        return img, mask

    def __len__(self):
        return len(self.names)
    
    @property
    def name(self):
        return 'sirstaug'
    

class IRSTDDataset(Data.Dataset):
    def __init__(self, base_dir='dataset\IRSTD-1k', mode='train', base_size=256):
        assert mode in ['train', 'test']

        if mode == 'train':
            with open(osp.join(base_dir, 'trainval.txt'), 'r') as f:
                self.names = f.readlines()
        elif mode == 'test':
            with open(osp.join(base_dir, 'test.txt'), 'r') as f:
                self.names = f.readlines()
        else:
            raise NotImplementedError
        self.mode = mode
        self.base_dir = base_dir
        self.names = [name.strip()+'.png' for name in self.names]

        self.img_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])


    def __getitem__(self, i):
        name = self.names[i]
        img_path = osp.join(self.base_dir, 'IRSTD1k_Img', name)
        label_path = osp.join(self.base_dir, 'IRSTD1k_Label', name)

        img = Image.open(img_path).convert('L')
        mask = Image.open(label_path).convert('L')

        img, mask = self.img_transform(img), self.mask_transform(mask)
        return img, mask

    @property
    def name(self):
        return 'IRSTD'

    def __len__(self):
        return len(self.names)

class NUAADataset(Data.Dataset):
    def __init__(self, base_dir='dataset/NUAA-SIRST', mode='train', base_size=256):
        assert mode in ['train', 'test']

        if mode == 'train':
            with open(osp.join(base_dir, 'img_idx/train_NUAA-SIRST.txt'), 'r') as f:
                self.names = f.readlines()
        elif mode == 'test':
            with open(osp.join(base_dir, 'img_idx/test_NUAA-SIRST.txt'), 'r') as f:
                self.names = f.readlines()
        else:
            raise NotImplementedError
        self.mode = mode
        self.base_dir = base_dir
        self.names = [name.strip()+'.png' for name in self.names]

        self.img_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])


    def __getitem__(self, i):
        name = self.names[i]
        img_path = osp.join(self.base_dir, 'images', name)
        label_path = osp.join(self.base_dir, 'masks', name)

        img = Image.open(img_path).convert('L')
        mask = Image.open(label_path).convert('L')

        img, mask = self.img_transform(img), self.mask_transform(mask)
        return img, mask

    @property
    def name(self):
        return 'NUAA'

    def __len__(self):
        return len(self.names)


class DAUBDataset(Data.Dataset):
    def __init__(self, base_dir='/home/public/DAUB/images/test', mode='test', base_size=256):
        assert mode in ['train', 'test']

        self.mode = mode
        if mode == 'train':
            self.img_dir = osp.join(base_dir, 'training')
            self.mask_dir = osp.join(base_dir, 'training')
        elif mode == 'test':
            self.img_dir = osp.join(base_dir, )
            self.mask_dir = osp.join(base_dir, )
        else:
            raise NotImplementedError

        self.img_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])

    def __getitem__(self, i):
        if self.mode == 'train': 
            img_path = osp.join(self.img_dir, '%d.bmp' % i)
            mask_path = osp.join(self.mask_dir, '%d.bmp' % i)
        elif self.mode == 'test':
            if i <=398:
                img_path = osp.join(self.img_dir,'data6', '%d.bmp' % i)
                mask_path = osp.join(self.mask_dir, 'data6', '%d.bmp' % i)
               
            elif i>398 and i <=1143:
                img_path = osp.join(self.img_dir,'data11', '%d.bmp' % (i-399))
                mask_path = osp.join(self.mask_dir, 'data11', '%d.bmp' % (i-399))
                
            elif i>1143 and i <=2643:
                img_path = osp.join(self.img_dir,'data12', '%d.bmp' % (i-1144))
                mask_path = osp.join(self.mask_dir, 'data12', '%d.bmp' % (i-1144))
               
            elif i>2643 and i <=3394:
                img_path = osp.join(self.img_dir,'data15', '%d.bmp' % (i-2644))
                mask_path = osp.join(self.mask_dir, 'data15', '%d.bmp' % (i-2644))
               
            elif i>3394 and i <=3894:
                img_path = osp.join(self.img_dir,'data18', '%d.bmp' % (i-3395))
                mask_path = osp.join(self.mask_dir, 'data18', '%d.bmp' % (i-3395))
               
            elif i>3894 and i <=4294:
                img_path = osp.join(self.img_dir,'data20', '%d.bmp' % (i-3895))
                mask_path = osp.join(self.mask_dir, 'data20', '%d.bmp' % (i-3895))
                
            else:
                img_path = osp.join(self.img_dir,'data21', '%d.bmp' % (i-4295))
                mask_path = osp.join(self.mask_dir, 'data21', '%d.bmp' % (i-4295))
               
              
        else:
            raise NotImplementedError
        
        img = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')

        img, mask = self.img_transform(img), self.mask_transform(mask)
        return img, mask

    def __len__(self):
        if self.mode == 'train':
            return 9978
        elif self.mode == 'test':
            return 4795
        else:
            raise NotImplementedError

    @property
    def name(self):
        return 'DAUB'
    def __len__(self):
        return len(self.names)


class IRDSTDataset(Data.Dataset):
    def __init__(self, base_dir='/home/public/IRDST/images', mode='test', base_size=256):
        assert mode in ['train', 'test']

        self.mode = mode
        # if mode == 'train':
        #     self.img_dir = osp.join(base_dir, 'training')
        #     self.mask_dir = osp.join(base_dir, 'training')
        # elif mode == 'test':
        self.img_dir = osp.join(base_dir, )
        self.mask_dir = osp.join(base_dir, )
        # else:
        #     raise NotImplementedError

        self.img_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((base_size, base_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])

        

    
    def __getitem__(self, i):
        # if self.mode == 'train': 
        #     img_path = osp.join(self.img_dir, '%d.bmp' % i)
        #     mask_path = osp.join(self.mask_dir, '%d.bmp' % i)
        # elif self.mode == 'test':
        # if i <=398:
        #     img_path = osp.join(self.img_dir,'data6', '%d.bmp' % i)
        #     mask_path = osp.join(self.mask_dir, 'data6', '%d.bmp' % i)
               
        # elif i>398 and i <=1143:
        #     img_path = osp.join(self.img_dir,'data11', '%d.bmp' % (i-399))
        #     mask_path = osp.join(self.mask_dir, 'data11', '%d.bmp' % (i-399))
                
        # elif i>1143 and i <=2643:
        #     img_path = osp.join(self.img_dir,'data12', '%d.bmp' % (i-1144))
        #     mask_path = osp.join(self.mask_dir, 'data12', '%d.bmp' % (i-1144))
               
        # elif i>2643 and i <=3394:
        #     img_path = osp.join(self.img_dir,'data15', '%d.bmp' % (i-2644))
        #     mask_path = osp.join(self.mask_dir, 'data15', '%d.bmp' % (i-2644))
               
        # elif i>3394 and i <=3894:
        #     img_path = osp.join(self.img_dir,'data18', '%d.bmp' % (i-3395))
        #     mask_path = osp.join(self.mask_dir, 'data18', '%d.bmp' % (i-3395))
               
        # elif i>3894 and i <=4294:
        #     img_path = osp.join(self.img_dir,'data20', '%d.bmp' % (i-3895))
        #     mask_path = osp.join(self.mask_dir, 'data20', '%d.bmp' % (i-3895))
                
        # else:
        #     img_path = osp.join(self.img_dir,'data21', '%d.bmp' % (i-4295))
        #     mask_path = osp.join(self.mask_dir, 'data21', '%d.bmp' % (i-4295))

        
        if i <=147:
            img_path = osp.join(self.img_dir,'2', '%d.bmp' % i)
            mask_path = osp.join(self.mask_dir, '2', '%d.bmp' % i)  
        elif i>147 and i <=214:
            img_path = osp.join(self.img_dir,'4', '%d.bmp' % (i-148))
            mask_path = osp.join(self.mask_dir, '4', '%d.bmp' % (i-148))  
        elif i>214 and i <=296:
            img_path = osp.join(self.img_dir,'6', '%d.bmp' % (i-215))
            mask_path = osp.join(self.mask_dir, '6', '%d.bmp' % (i-215))  
        elif i>296 and i <=1336:
            img_path = osp.join(self.img_dir,'8', '%d.bmp' % (i-297))
            mask_path = osp.join(self.mask_dir, '8', '%d.bmp' % (i-297)) 
        elif i>1336 and i <=1563:
            img_path = osp.join(self.img_dir,'10', '%d.bmp' % (i-1337))
            mask_path = osp.join(self.mask_dir, '10', '%d.bmp' % (i-1337))
        elif i>1563 and i <=1871:
            img_path = osp.join(self.img_dir,'12', '%d.bmp' % (i-1564))
            mask_path = osp.join(self.mask_dir, '12', '%d.bmp' % (i-1564))
        elif i>1871 and i <=1976:
            img_path = osp.join(self.img_dir,'14', '%d.bmp' % (i-1872))
            mask_path = osp.join(self.mask_dir, '14', '%d.bmp' % (i-1872))
        elif i>1976 and i <=2114:
            img_path = osp.join(self.img_dir,'16', '%d.bmp' % (i-1977))
            mask_path = osp.join(self.mask_dir, '16', '%d.bmp' % (i-1977))
        elif i>2114 and i <=2235:
            img_path = osp.join(self.img_dir,'18', '%d.bmp' % (i-2115))
            mask_path = osp.join(self.mask_dir, '18', '%d.bmp' % (i-2115))
        elif i>2235 and i <=2292:
            img_path = osp.join(self.img_dir,'20', '%d.bmp' % (i-2236))
            mask_path = osp.join(self.mask_dir, '20', '%d.bmp' % (i-2236))
        elif i>2292 and i <=2795:
            img_path = osp.join(self.img_dir,'22', '%d.bmp' % (i-2293))
            mask_path = osp.join(self.mask_dir, '22', '%d.bmp' % (i-2293))
        elif i>2795 and i <=3002:
            img_path = osp.join(self.img_dir,'24', '%d.bmp' % (i-2796))
            mask_path = osp.join(self.mask_dir, '24', '%d.bmp' % (i-2796))
        elif i>3002 and i <=3421:
            img_path = osp.join(self.img_dir,'26', '%d.bmp' % (i-3003))
            mask_path = osp.join(self.mask_dir, '26', '%d.bmp' % (i-3003))
        elif i>3421 and i <=3772:
            img_path = osp.join(self.img_dir,'28', '%d.bmp' % (i-3422))
            mask_path = osp.join(self.mask_dir, '28', '%d.bmp' % (i-3422))
        elif i>3772 and i <=3839:
            img_path = osp.join(self.img_dir,'30', '%d.bmp' % (i-3773))
            mask_path = osp.join(self.mask_dir, '30', '%d.bmp' % (i-3773))
        elif i>3839 and i <=4339:
            img_path = osp.join(self.img_dir,'32', '%d.bmp' % (i-3840))
            mask_path = osp.join(self.mask_dir, '32', '%d.bmp' % (i-3840))
        elif i>4339 and i <=4483:
            img_path = osp.join(self.img_dir,'34', '%d.bmp' % (i-4340))
            mask_path = osp.join(self.mask_dir, '34', '%d.bmp' % (i-4340))
        elif i>4483 and i <=4531:
            img_path = osp.join(self.img_dir,'36', '%d.bmp' % (i-4484))
            mask_path = osp.join(self.mask_dir, '36', '%d.bmp' % (i-4484))
        elif i>4531 and i <=5570:
            img_path = osp.join(self.img_dir,'38', '%d.bmp' % (i-4532))
            mask_path = osp.join(self.mask_dir, '38', '%d.bmp' % (i-4532))
        elif i>5570 and i <=5962:
            img_path = osp.join(self.img_dir,'40', '%d.bmp' % (i-5571))
            mask_path = osp.join(self.mask_dir, '40', '%d.bmp' % (i-5571))
        elif i>5962 and i <=6023:
            img_path = osp.join(self.img_dir,'42', '%d.bmp' % (i-5963))
            mask_path = osp.join(self.mask_dir, '42', '%d.bmp' % (i-5963))
        elif i>6023 and i <=7522:
            img_path = osp.join(self.img_dir,'44', '%d.bmp' % (i-6024))
            mask_path = osp.join(self.mask_dir, '44', '%d.bmp' % (i-6024))
        elif i>7522 and i <=7667:
            img_path = osp.join(self.img_dir,'46', '%d.bmp' % (i-7523))
            mask_path = osp.join(self.mask_dir, '46', '%d.bmp' % (i-7523))
        elif i>7667 and i <=8133:
            img_path = osp.join(self.img_dir,'48', '%d.bmp' % (i-7668))
            mask_path = osp.join(self.mask_dir, '48', '%d.bmp' % (i-7668))
        elif i>8133 and i <=8633:
            img_path = osp.join(self.img_dir,'50', '%d.bmp' % (i-8134))
            mask_path = osp.join(self.mask_dir, '50', '%d.bmp' % (i-8134))
        elif i>8633 and i <=9235:
            img_path = osp.join(self.img_dir,'52', '%d.bmp' % (i-8634))
            mask_path = osp.join(self.mask_dir, '52', '%d.bmp' % (i-8634))
        elif i>9235 and i <=10678:
            img_path = osp.join(self.img_dir,'56', '%d.bmp' % (i-9236))
            mask_path = osp.join(self.mask_dir, '56', '%d.bmp' % (i-9236))
        elif i>10678 and i <=10763:
            img_path = osp.join(self.img_dir,'58', '%d.bmp' % (i-10679))
            mask_path = osp.join(self.mask_dir, '58', '%d.bmp' % (i-10679))
        elif i>10763 and i <=10823:
            img_path = osp.join(self.img_dir,'62', '%d.bmp' % (i-10764))
            mask_path = osp.join(self.mask_dir, '62', '%d.bmp' % (i-10764))
        elif i>10823 and i <=11186:
            img_path = osp.join(self.img_dir,'64', '%d.bmp' % (i-10824))
            mask_path = osp.join(self.mask_dir, '64', '%d.bmp' % (i-10824))
        elif i>11186 and i <=11316:
            img_path = osp.join(self.img_dir,'66', '%d.bmp' % (i-11187))
            mask_path = osp.join(self.mask_dir, '66', '%d.bmp' % (i-11187))
        elif i>11316 and i <=12291:
            img_path = osp.join(self.img_dir,'68', '%d.bmp' % (i-11317))
            mask_path = osp.join(self.mask_dir, '68', '%d.bmp' % (i-11317))
        elif i>12291 and i <=13247:
            img_path = osp.join(self.img_dir,'70', '%d.bmp' % (i-12292))
            mask_path = osp.join(self.mask_dir, '70', '%d.bmp' % (i-12292))
        elif i>13247 and i <=14216:
            img_path = osp.join(self.img_dir,'72', '%d.bmp' % (i-13248))
            mask_path = osp.join(self.mask_dir, '72', '%d.bmp' % (i-13248))
        elif i>14216 and i <=15176:
            img_path = osp.join(self.img_dir,'74', '%d.bmp' % (i-14217))
            mask_path = osp.join(self.mask_dir, '74', '%d.bmp' % (i-14217))
        elif i>15176 and i <=15410:
            img_path = osp.join(self.img_dir,'76', '%d.bmp' % (i-15177))
            mask_path = osp.join(self.mask_dir, '76', '%d.bmp' % (i-15177))
        elif i>15410 and i <=15790:
            img_path = osp.join(self.img_dir,'80', '%d.bmp' % (i-15411))
            mask_path = osp.join(self.mask_dir, '80', '%d.bmp' % (i-15411))
        elif i>15790 and i <=15970:
            img_path = osp.join(self.img_dir,'82', '%d.bmp' % (i-15791))
            mask_path = osp.join(self.mask_dir, '82', '%d.bmp' % (i-15791))
        elif i>15970 and i <=16072:
            img_path = osp.join(self.img_dir,'84', '%d.bmp' % (i-15971))
            mask_path = osp.join(self.mask_dir, '84', '%d.bmp' % (i-15971))
        elif i>16072 and i <=16106:
            img_path = osp.join(self.img_dir,'86', '%d.bmp' % (i-16073))
            mask_path = osp.join(self.mask_dir, '86', '%d.bmp' % (i-16073))
        elif i>16106 and i <=16177:
            img_path = osp.join(self.img_dir,'88', '%d.bmp' % (i-16107))
            mask_path = osp.join(self.mask_dir, '88', '%d.bmp' % (i-16107))
        elif i>16177 and i <=16507:
            img_path = osp.join(self.img_dir,'90', '%d.bmp' % (i-16178))
            mask_path = osp.join(self.mask_dir, '90', '%d.bmp' % (i-16178))
        else:
            img_path = osp.join(self.img_dir,'92', '%d.bmp' % (i-16508))
            mask_path = osp.join(self.mask_dir, '92', '%d.bmp' % (i-16508))
        
        img = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')

        img, mask = self.img_transform(img), self.mask_transform(mask)
        return img, mask

    def __len__(self):
        if self.mode == 'train':
            return 9978
        elif self.mode == 'test':
            return 20258
        else:
            raise NotImplementedError

    @property
    def name(self):
        return 'IRDST'
    

