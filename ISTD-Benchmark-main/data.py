import torch.utils.data as Data
import torchvision.transforms as transforms

from PIL import Image
import os
import os.path as osp

__all__ = ['SirstAugDataset', 'MDFADataset', 'MergedDataset', 'IRSTDDataset','NUAADataset','DAUBDataset']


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
        return 'daub'
    
import pdb
class MWIRSTDDataset(Data.Dataset):
    def __init__(self, base_dir='dataset/NUAA-SIRST', mode='train', base_size=512):
        assert mode in ['train', 'test']

        if mode == 'train':
            with open(osp.join(base_dir, 'train_MWIRSTD.txt'), 'r') as f:
                self.names = f.read().splitlines()
        elif mode == 'test':
            with open(osp.join(base_dir, 'test_MWIRSTD.txt'), 'r') as f:
                self.names = f.read().splitlines()
        else:
            raise NotImplementedError
        self.mode = mode
        self.base_dir = base_dir
        
        # self.names = [name.strip()+'.png' for name in self.names]

        self.img_transform = transforms.Compose([
            # transforms.Resize((base_size, base_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            # transforms.Resize((base_size, base_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])
        # pdb.set_trace()

    def __getitem__(self, i):
        name = self.names[i]
        img_path=name.replace(name.split("/")[0], '')
        img_path=img_path.replace(img_path.split("/")[-1][-4:],'')
        seq_num=img_path.split("/")[1]
        img_num=img_path.split("/")[2]
        image_path = self.base_dir + '/images' + img_path + '.jpg'
        label_path = self.base_dir + '/masks' + img_path + '.png'

        img = Image.open(image_path).convert('L')
        mask = Image.open(label_path).convert('L')
        
        img, mask = self.img_transform(img), self.mask_transform(mask)
        return img, mask,seq_num,img_num

    @property
    def name(self):
        return 'MWIRSTD'

    def __len__(self):
        return len(self.names)


class NUDTMWIRSDTDataset(Data.Dataset):
    def __init__(self, base_dir='dataset/NUAA-SIRST', mode='train', base_size=512):
        assert mode in ['train', 'test']

        if mode == 'train':
            with open(osp.join(base_dir, 'train_NUDTMIRSDT.txt'), 'r') as f:
                self.names = f.read().splitlines()
        elif mode == 'test':
            with open(osp.join(base_dir, 'test_NUDTMIRSDT.txt'), 'r') as f:
                self.names = f.read().splitlines()
        else:
            raise NotImplementedError
        self.mode = mode
        self.base_dir = base_dir
        
        # self.names = [name.strip()+'.png' for name in self.names]

        self.img_transform = transforms.Compose([
            # transforms.Resize((base_size, base_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            # transforms.Resize((base_size, base_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])
        # pdb.set_trace()

    def __getitem__(self, i):
        name = self.names[i]
        img_path=name.replace(name.split("/")[0], '')
        img_path=img_path.replace(img_path.split("/")[-1][-4:],'')
        seq_num=img_path.split("/")[1]
        img_num=img_path.split("/")[2]
        image_path = self.base_dir + '/images' + img_path + '.png'
        label_path = self.base_dir + '/masks' + img_path + '.png'

        img = Image.open(image_path).convert('L')
        mask = Image.open(label_path).convert('L')

        img, mask = self.img_transform(img), self.mask_transform(mask)
        return img, mask,seq_num,img_num

    @property
    def name(self):
        return 'NUDTMWIRSDT'

    def __len__(self):
        return len(self.names)
