"""Tek urun kirpintisi icin taze/curuk siniflandiricisi (MobileNetV3-Small)."""
import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

BOY = 160
ORT = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def ag_olustur():
    ag = mobilenet_v3_small(weights=None)
    ag.classifier[3] = nn.Linear(ag.classifier[3].in_features, 1)
    return ag


def hazirla(bgr):
    interp = cv2.INTER_AREA if min(bgr.shape[:2]) > BOY else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(bgr, (BOY, BOY), interpolation=interp), cv2.COLOR_BGR2RGB)
    return ((rgb.astype(np.float32) / 255.0 - ORT) / STD).transpose(2, 0, 1)


class Siniflandirici:
    def __init__(self, yol):
        paket = torch.load(yol, map_location="cpu", weights_only=True)  # yalnizca sayisal veri okunur
        self.ag = ag_olustur()
        self.ag.load_state_dict(paket["agirlik"])
        self.ag.eval()
        self.sicaklik = float(paket.get("sicaklik", 1.0))

    @torch.inference_mode()
    def tahmin(self, kirpintilar):
        """Her kirpinti icin curuk olma olasiligi (0-1)."""
        if not kirpintilar:
            return []
        x = torch.from_numpy(np.stack([hazirla(k) for k in kirpintilar]))
        return torch.sigmoid(self.ag(x).squeeze(1) / self.sicaklik).tolist()
