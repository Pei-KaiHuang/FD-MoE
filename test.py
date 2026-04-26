import yaml
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

from models import OCC_FAS_MoE
from datasets import OCC_FAS

with open("config.yaml", 'r') as rf:
    cfg = yaml.safe_load(rf)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def evaluate(model, loader, device):
    model.eval()
    all_labels = []
    all_scores = []

    with torch.no_grad():
        for images, labels, _, _, _, _ in loader:
            images = images.to(device)
            labels = labels.to(device)

            out = model(images)
            logits = out['logits']
            probs = F.softmax(logits, dim=1)[:, 1]

            all_labels.append(labels.cpu())
            all_scores.append(probs.cpu())

    all_labels = torch.cat(all_labels).numpy()
    all_scores = torch.cat(all_scores).numpy()

    auc = roc_auc_score(all_labels, all_scores)

    fpr, tpr, thresholds = roc_curve(all_labels, all_scores)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer_threshold = thresholds[eer_idx]
    preds = (all_scores >= eer_threshold).astype(int)
    far = ((preds == 1) & (all_labels == 0)).sum() / (all_labels == 0).sum()
    frr = ((preds == 0) & (all_labels == 1)).sum() / (all_labels == 1).sum()
    hter = (far + frr) / 2

    return hter, auc


test_set = OCC_FAS(cfg['dataset']['test_set'], cfg['dataset']['root'], False)
test_loader = DataLoader(test_set, batch_size=16, shuffle=False)

print("Test samples:", len(test_set.datas))

model = OCC_FAS_MoE(use_occ=cfg['use_occ'], top_k=cfg['topk'], moe_experts=cfg['K']).to(device)

ckpt_path = cfg['ckpt_path']
ckpt = torch.load(ckpt_path, map_location=device)

model.load_state_dict(ckpt["model_state"])

hter, auc = evaluate(model, test_loader, device)

print(f"Test HTER = {hter:.4f}")
print(f"Test AUC  = {auc:.4f}")
