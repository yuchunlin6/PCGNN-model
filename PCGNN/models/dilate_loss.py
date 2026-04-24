


import torch
from models.layers import soft_dtw
from models.layers import path_soft_dtw
import os
os.environ['CUDA_VISIBALE_DEVICES'] = "0, 1, 2"

def dilate_loss(outputs, targets):
    # outputs, targets: shape (batch_size, N_output, 1)
    gamma = 0.001
    #device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    device = torch.device("cuda:0" )
    batch_size, N_output = outputs.shape[0:2]
    loss_shape = 0
    softdtw_batch = soft_dtw.SoftDTWBatch.apply
    D = torch.zeros((batch_size, N_output, N_output)).to(device)
    for k in range(batch_size):
        Dk = soft_dtw.pairwise_distances(targets[k, :, :].view(-1, 1), outputs[k, :, :].view(-1, 1))
        D[k:k + 1, :, :] = Dk
    loss_shape = softdtw_batch(D, gamma)

    path_dtw = path_soft_dtw.PathDTWBatch.apply
    path = path_dtw(D, gamma)
    Omega = soft_dtw.pairwise_distances(torch.range(1, N_output).view(N_output, 1)).to(device)
    loss_temporal = torch.sum(path * Omega) / (N_output * N_output)
    alpha = 0.5
    loss = alpha * loss_shape + (1 - alpha) * loss_temporal
    return loss, loss_shape, loss_temporal