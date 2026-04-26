import os
import random
import cv2
from torch.utils.data import Dataset, Sampler
from torchvision import transforms


class BalancedBatchSampler(Sampler):
    def __init__(self, labels, batch_size=4, ratio=(1,3)):
        self.labels = labels
        self.batch_size = batch_size
        r0 = round(batch_size * ratio[0] / (ratio[0] + ratio[1]))
        r1 = batch_size - r0
        self.ratio = (r0, r1)

        self.indices_0 = [i for i, l in enumerate(labels) if l == 0]
        self.indices_1 = [i for i, l in enumerate(labels) if l == 1]

        self.num_batches = len(labels) // batch_size

    def __iter__(self):
        random.shuffle(self.indices_0)
        random.shuffle(self.indices_1)

        cycle_0 = iter(self._cycle(self.indices_0))
        cycle_1 = iter(self._cycle(self.indices_1))

        for _ in range(self.num_batches):
            batch = []
            batch += [next(cycle_0) for _ in range(self.ratio[0])]
            batch += [next(cycle_1) for _ in range(self.ratio[1])]
            random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches

    def _cycle(self, indices):
        while True:
            for idx in indices:
                yield idx


class OCC_FAS(Dataset):
    def __init__(self, protocol_file, root_dir, is_Train=False):
        super().__init__()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.is_Train = is_Train
        self.datas = []
        self.labels = []
        self.lf = []
        self.sf = []
        self.lo = []
        self.so = []

        with open(os.path.join(root_dir, protocol_file), "r") as f:
            lines = f.readlines()
        
        for line in lines:
            filename = line.strip()
            if filename == "":
                continue
            img_path = os.path.join(root_dir, filename)
            if os.path.exists(img_path):
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                self.datas.append(img)
                if filename[0] == 'L':
                    self.labels.append(0)
                    self.lf.append(1)
                    self.sf.append(0)
                    self.so.append(0)
                    if filename[-6] == 'M' or filename[-6] == 'G':
                        self.lo.append(1)
                    else:
                        self.lo.append(0)
                else:
                    self.labels.append(1)
                    self.sf.append(1)
                    if filename[-5] == 'X':
                        self.lf.append(0)
                        self.lo.append(0)
                        if filename[-6] == 'M' or filename[-6] == 'G':
                            self.so.append(1)
                        else:
                            self.so.append(0)
                    elif filename[-5] == 'O':
                        self.so.append(0)
                        self.lf.append(0)
                        self.lo.append(1)
                    else:
                        self.so.append(0)
                        self.lf.append(1)
                        self.lo.append(1)
            else:
                print(f"Warning: {img_path} not found.")

        if len(self.datas) != len(self.lo) or len(self.labels) != len(self.sf):
            print("wrong")
    
    def __getitem__(self, index):
        img = self.datas[index]
        label = self.labels[index]
        lf = self.lf[index]
        sf = self.sf[index]
        lo = self.lo[index]
        so = self.so[index]

        img1 = self.transform(img)

        return img1, label, lf, sf, lo, so

    def __len__(self):
        return len(self.labels)
    


if __name__ == '__main__':
    pass