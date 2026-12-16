"""Extraction d'embeddings avec un encodeur pré-entraîné (nécessite torch).
Les images fournies doivent être déjà prétraitées (crop + CLAHE, 224x224)."""
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class _ImgDataset(Dataset):
    def __init__(self, paths, size=224):
        self.paths, self.size = list(paths), size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i])
        if img is None:
            raise FileNotFoundError(self.paths[i])
        img = cv2.cvtColor(cv2.resize(img, (self.size, self.size)), cv2.COLOR_BGR2RGB)
        img = (img.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1))


def build_backbone(name="resnet50", pretrained=True):
    """Retourne un modèle qui sort un vecteur par image (sans la couche de classification)."""
    if name == "resnet50":
        from torchvision import models
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Identity()          # sortie : 2048 dimensions
        return m
    if name == "dino_vits16":
        import timm                    # installé par défaut sur Kaggle ; Internet requis
        return timm.create_model("vit_small_patch16_224.dino", pretrained=pretrained,
                                 num_classes=0)  # sortie : 384 dimensions
    raise ValueError(name)


@torch.no_grad()
def extract_embeddings(model, paths, device=None, batch_size=64, size=224, num_workers=2):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    dl = DataLoader(_ImgDataset(paths, size), batch_size=batch_size,
                    shuffle=False, num_workers=num_workers)
    out = []
    for x in tqdm(dl):
        out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out)
