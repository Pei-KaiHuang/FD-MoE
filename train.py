import logging
import os
import yaml
import numpy as np
import random
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, roc_curve

from models import OCC_FAS_MoE
from datasets import OCC_FAS, BalancedBatchSampler
from losses import *


with open("config.yaml", 'r') as rf:
    cfg = yaml.safe_load(rf)

os.makedirs("logs", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

infos = f"{os.path.basename(cfg['dataset']['train_set'])}_{cfg['topk']}_{cfg['K']}_{cfg['loss']['con']}_{cfg['loss']['sup']}"
log_filename = f"logs/{infos}.log"
logging.basicConfig(
    filename=log_filename,
    filemode="w",
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logger = logging.getLogger()
logger.addHandler(logging.StreamHandler())

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)


class MemoryBank:
    def __init__(self, dim, capacity=16, device='cuda'):
        self.capacity = capacity
        self.device = device
        self.bank = torch.zeros(capacity, dim, device=device)
        self.ptr = 0
        self.full = False

    @torch.no_grad()
    def enqueue(self, feats):
        """
        feats: (N, D), already detached
        """
        n = feats.size(0)
        if n == 0:
            return

        if n >= self.capacity:
            self.bank[:] = feats[-self.capacity:]
            self.ptr = 0
            self.full = True
            return

        end = self.ptr + n
        if end <= self.capacity:
            self.bank[self.ptr:end] = feats
        else:
            first = self.capacity - self.ptr
            self.bank[self.ptr:] = feats[:first]
            self.bank[:end - self.capacity] = feats[first:]

        self.ptr = end % self.capacity
        if self.ptr == 0:
            self.full = True

    def get(self):
        if self.full:
            return self.bank
        else:
            return self.bank[:self.ptr]
        

train_set = OCC_FAS(cfg['dataset']['train_set'], cfg['dataset']['root'], True)
val_set = OCC_FAS(cfg['dataset']['val_set'], cfg['dataset']['root'], False)
print(f"trainset size: {len(train_set.datas)}")
print(f"valset size: {len(val_set.datas)}")

sampler = BalancedBatchSampler(train_set.labels, batch_size=cfg['batch_size'], ratio=(1,3))
train_loader = DataLoader(train_set, batch_sampler=sampler)
val_loader = DataLoader(val_set, batch_size=cfg['batch_size'], shuffle=False)

model = OCC_FAS_MoE(use_occ=cfg['use_occ'], top_k=cfg['topk'], moe_experts=cfg['K'])
model.to(device)
opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])

bank_size = cfg['banksize']
MB_LF = MemoryBank(model.hidden_dim, bank_size, device)
MB_SF = MemoryBank(model.hidden_dim, bank_size, device)
MB_RO = MemoryBank(model.hidden_dim, bank_size, device)
MB_SO = MemoryBank(model.hidden_dim, bank_size, device)
        

def train_one_step(model, batch, optimizer, device, cfg):
    use_occ = cfg['use_occ']
    model.train()
    images, labels, lf, sf, lo, so = batch
    images = images.to(device)
    labels = labels.to(device).long()
    lf = lf.to(device)
    sf = sf.to(device)
    lo = lo.to(device)
    so = so.to(device)

    out = model(images)
    
    # ============= classification loss =============
    logits = out['logits']
    ce_loss = F.cross_entropy(logits, labels)

    # ============= contrastive loss =============
    out_live = out['out_live']
    out_spoof = out['out_spoof']
    out_locc = out['out_locc']
    out_socc = out['out_socc']
    mask0 = (lf == 1)
    mask1 = (sf == 1)
    mask2 = (lo == 1)
    mask3 = (so == 1)

    f_lf = out_live[mask0]
    f_sf = out_spoof[mask1]
    f_ro = out_locc[mask2]
    f_so = out_socc[mask3]

    loss_lf = contrastive_loss(
        f_lf, MB_LF.get(), [MB_SF.get(), MB_RO.get(), MB_SO.get()]
    )

    loss_sf = contrastive_loss(
        f_sf, MB_SF.get(), [MB_LF.get(), MB_RO.get(), MB_SO.get()]
    )

    loss_ro = contrastive_loss(
        f_ro, MB_RO.get(), [MB_LF.get(), MB_SF.get(), MB_SO.get()]
    )

    loss_so = contrastive_loss(
        f_so, MB_SO.get(), [MB_LF.get(), MB_SF.get(), MB_RO.get()]
    )

    contrastive_loss = loss_lf + loss_sf + loss_ro + loss_so

    
    # ============= act_loss ============= 
    out_live = out['out_live']
    out_spoof = out['out_spoof']
    out_locc = out['out_locc']
    out_socc = out['out_socc']

    mask0 = (lf == 0)
    mask1 = (sf == 0)
    
    sup_live = out_live[mask0]
    sup_spoof = out_spoof[mask1]
    
    act_loss = 0
    if sup_live.shape[0] > 0:
        act_loss += zero_loss_l2(sup_live)
    if sup_spoof.shape[0] > 0:
        act_loss += zero_loss_l2(sup_spoof)

    if use_occ:
        mask2 = (lo == 0)
        mask3 = (so == 0)
        sup_locc = out_locc[mask2]
        sup_socc = out_socc[mask3]
        if out_locc.shape[0] > 0:
            act_loss += zero_loss_l2(sup_locc)
        if out_socc.shape[0] > 0:
            act_loss += zero_loss_l2(sup_socc)

    
    # total
    loss =  cfg['loss']['con'] * contrastive_loss + cfg['loss']['sup'] * act_loss + ce_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    preds = logits.argmax(dim=1)

    with torch.no_grad():
        MB_LF.enqueue(f_lf.detach())
        MB_SF.enqueue(f_sf.detach())
        MB_RO.enqueue(f_ro.detach())
        MB_SO.enqueue(f_so.detach())

    return {
        'loss': loss.item(),
        'act_loss': act_loss.item(),
        'cont_loss': contrastive_loss.item(),
        'ce_loss': ce_loss.item()
    }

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


bhter = 50
bauc = 0

for epoch in range(cfg['num_epochs']):
    
    loss = act = cont = ce = total = 0

    for i, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
        metrics = train_one_step(model, batch, opt, device, cfg)
        loss += metrics['loss']
        act += metrics['act_loss']
        cont += metrics['cont_loss']
        lb += metrics['lb_loss']
        ce += metrics['ce_loss']
        total += len(batch)

    avg_loss = loss / total
    avg_act = act / total
    avg_cont = cont / total
    avg_ce = ce / total

    logger.info(f"Epoch {epoch}")
    logger.info(f"Train loss={avg_loss:.4f} ce={avg_ce:.4f}")
    logger.info(f"       sup={avg_act:.4f} cont={avg_cont:.4f}")

    hter_e, auc_e = evaluate(model, val_loader, device)
    logger.info(f"Eval  HTER={hter_e:.4f}  AUC={auc_e:.4f}")

    logger.info("________________________")

    if hter_e < bhter:
        bhter = hter_e
        bauc = auc_e
        
        ckpt_path = f"checkpoints/{infos}_{hter_e:03}_{auc_e:03}.pth"
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "test_hter": hter_e,
            "test_auc": auc_e
        }, ckpt_path)
        logger.info(f"Saved checkpoint: {ckpt_path}")
        
print(bhter)
print(bauc)