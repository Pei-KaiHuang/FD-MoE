import torch
import torch.nn.functional as F

def zero_loss_l2(features):
    return torch.mean(features ** 2)

def contrastive_loss(f, bank_pos, bank_neg_list, temperature=1):
    if f.size(0) == 0 or bank_pos.size(0) == 0:
        return torch.tensor(0.0, device=f.device)

    f = F.normalize(f, dim=1)
    pos = F.normalize(bank_pos, dim=1)

    pos_sim = torch.mm(f, pos.t()) / temperature
    pos_sim = pos_sim.mean(dim=1)

    neg_sims = []
    for bank_neg in bank_neg_list:
        if bank_neg.size(0) > 0:
            neg = F.normalize(bank_neg, dim=1)
            neg_sims.append(torch.mm(f, neg.t()) / temperature)

    if len(neg_sims) == 0:
        return torch.tensor(0.0, device=f.device)

    neg_sim = torch.cat(neg_sims, dim=1)

    loss = -pos_sim + torch.logsumexp(neg_sim, dim=1)
    return loss.mean()