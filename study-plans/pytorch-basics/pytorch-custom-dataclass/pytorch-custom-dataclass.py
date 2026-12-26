import torch
from torch.utils.data import Dataset

class CSVDataset(Dataset):
    def __init__(self, data: list, label_col: int):
        self.data = data 
        self.label_col = label_col

    def __len__(self) -> int:
        """
        Returns the number of rows.
        """
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (features, label) as float32 tensors of shapes (D,) and (1,).
        """
        data = torch.tensor(self.data,dtype=torch.float32)
        label = data[idx,self.label_col]
        mask = torch.ones(data.shape[1],dtype=torch.bool)
        mask[self.label_col] = False
        features = data[idx,mask]
        print(features)
        print(label.shape)
        return (features,label.unsqueeze(0))
        
