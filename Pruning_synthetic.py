# -*- coding: utf-8 -*-
"""
Created on Sun Mar 22 23:40:55 2026

@author: yzyja
"""

import torch
from models import *
import matplotlib.pyplot as plt
from synthetic import latent_function
import torch.nn as nn
import tqdm
import copy

torch.manual_seed(0)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    # Fixed input shape (1000x1) — lets cuDNN pick fast algorithms.
    torch.backends.cudnn.benchmark = True

PATH = 'dnn_synthetic_data.pt'
dnn = torch.load(PATH, weights_only = False)
dnn_static = torch.load(PATH, weights_only = False)



dnn.to(device)
dnn_static.to(device)
dnn.train()
dnn_static.eval()
X_all = torch.linspace(0,10,5000, device=device)
X_all = X_all.unsqueeze(1)

X_task = torch.empty_like(X_all)
X_task.uniform_(3, 7)
# latent_function is NumPy-only; targets below use teacher output Y_static, not Y_task.

optim = torch.optim.Adam(dnn.parameters(), lr = 0.003)

with torch.no_grad():
    Y_static = dnn_static(X_task)
mse = nn.MSELoss()
modelLosses = []
actLosses = []
act_nums = []

# Log metrics every N inner steps to cut GPU→CPU syncs (.item()); set to 1 for full curves.
METRIC_LOG_EVERY = 10


neuron_pruning_threshold = 0.001
model_loss_threshold = 0.05
layer_pruning_threshold = 0.5
dnn.neuron_pruning_threshold = neuron_pruning_threshold

torch.save(dnn, 'dnn_before_prune.pt')
dnn.hookup()
pruned = False
model_loss = 0
dnn(X_task)
for epoch in tqdm.tqdm(range(100)):
    pruned = False
    #Sparifying the network by forcing activations to zero
    #Neuron sparification
    
    # if pruned and model_loss > model_loss_threshold:

    #     dnn.unhook()
    #     print('Reload ...')
    #     dnn = torch.load('dnn_before_prune.pt', weights_only = False)
    #     dnn.hookup()
        
    if model_loss <= model_loss_threshold:
        # print(len(dnn.activations))
        #Removing layers with most of activations
        act_vals = list(dnn.activations.values())
        ratios = torch.stack([a[1] for a in act_vals])
        val, remove_layer_idx = torch.min(ratios, 0)
        remove_layer_idx = int(remove_layer_idx)
        
        #Either prune layer or prune neurons
        if act_vals[remove_layer_idx][1].item() < layer_pruning_threshold and 0 < remove_layer_idx < len(dnn.net) - 1:
            dnn.unhook()
            torch.save(dnn, 'dnn_before_prune.pt')
            dnn.remove_layer(remove_layer_idx, calibration_inputs=X_task)
            dnn.hookup()
            print(f'Layer pruned...{len(dnn.activations)}')
            pruned = True

        #Removing neurons with small activations
        else:
            
            _ = dnn(X_task)
            net = dnn.net
            linear_idx = [i for i, m in enumerate(net) if isinstance(m, nn.Linear)]
            act_list = [
                dnn.activations[k]
                for k in sorted(dnn.activations.keys(), key=lambda n: int(n.split('.')[-1]))
            ]
            n_pairs = min(len(linear_idx) - 1, len(act_list))
            # print(f'Neuron pruning...{len(dnn.activations)} (pairs {n_pairs})')
            for j in range(n_pairs):
                a = act_list[j]
                keep_idx = torch.where(a[0].abs().mean(dim=0) > neuron_pruning_threshold)[0]
                if len(keep_idx) == 0:
                    keep_idx = torch.tensor([0], device=a[0].device, dtype=torch.long)
                li, lj = linear_idx[j], linear_idx[j + 1]
                layer = net[li]
                next_layer = net[lj]
                dev = layer.weight.device
                dtype = layer.weight.dtype
                in_dim = layer.in_features
                new_layer = nn.Linear(in_dim, len(keep_idx)).to(device=dev, dtype=dtype)
                new_next_layer = nn.Linear(len(keep_idx), next_layer.out_features).to(
                    device=dev, dtype=dtype
                )
                with torch.no_grad():
                    new_layer.weight.copy_(layer.weight[keep_idx, :])
                    new_layer.bias.copy_(layer.bias[keep_idx])
                    new_next_layer.weight.copy_(next_layer.weight[:, keep_idx])
                    new_next_layer.bias.copy_(next_layer.bias)
                net[li] = new_layer
                net[lj] = new_next_layer
                
    for inner in range(3000):
        model_loss = mse(dnn(X_task), Y_static)
        act_loss = sum(a[0].abs().mean() for a in dnn.activations.values())
        
        if inner % METRIC_LOG_EVERY == 0:
            modelLosses.append(model_loss.detach().item())
            actLosses.append(act_loss.detach().item())
            act_nums.append(sum(p.numel() for p in dnn.parameters()))
        
        # loss = act_loss + 0.1*torch.log(0.05-model_loss)
        
        optim.zero_grad()    
        if model_loss > model_loss_threshold:
            model_loss.backward()
        else:
            act_loss.backward()
        
        optim.step()






dnn.eval()

Y_pred_all = dnn(X_all)
Y_pred_all_static = dnn_static(X_all)

plt.figure()
plt.plot(modelLosses)
plt.plot(act_nums, color = 'red')

plt.figure()



plt.plot(X_all.detach().numpy(), Y_pred_all_static.detach().numpy(),color='blue')
plt.plot(X_all.detach().numpy(), Y_pred_all.detach().numpy(),'--',color='red')
print(f'Neuron prunning threshold: {neuron_pruning_threshold}')
print(f'Layer pruning threshold: {layer_pruning_threshold}')
print(f'Pruning_ratio: {act_nums[-1]/act_nums[0]}')
print(f'Model loss: {modelLosses[-1]}')
