'''
### Program 

## Features:


## Todos / Questions:


'''

import os
import cv2
import math 
from copy import deepcopy 
from matplotlib import pyplot as plt 
import numpy as np
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import json 
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.utils import save_image, make_grid

# import T5 (we use the T5 Encoder only)
from transformers import T5Tokenizer, T5ForConditionalGeneration
# import VQVAE for loading the pretrained weights
from fsq_transformer import FSQ_Transformer, init_transformer, patch_seq_to_img, img_to_patch_seq

# from utils_dpct_gendim_crossattn import *
from utils_dit_gendim_crossattn import *


# function to expand dims of tensor x to match that of tensor y 
def expand_dims_to_match(x, y):
    while len(x.shape) < len(y.shape):
        x = x.unsqueeze(-1)
    return x 


# fetch dataset - using data loader
def mnist_dl(img_size, batch_size):
    tf = torchvision.transforms.Compose([
        # torchvision.transforms.Resize(img_size),  # args.image_size 
        # torchvision.transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(0.5, 0.5) # equivalent to transforming pixel values from range [0,1] to [-1,1]
    ])
    dataset = MNIST(
        "/home/vivswan/experiments/fsq/dataset_mnist",
        train=True,
        download=True,
        transform=tf,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=16)
    return dataloader


# utility function to freeze model
def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False) 

# utility function to load model weights from checkpoint - loads to the device passed as 'device' argument
def load_ckpt(checkpoint_path, model, optimizer=None, scheduler=None, device=torch.device('cpu'), mode='eval'):
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    if mode == 'eval':
        model.eval() 
        return model
    else:
        model.train()
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if scheduler is not None:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            return model, optimizer, scheduler
        else:
            return model, optimizer
        
# utility function to save a checkpoint (model_state, optimizer_state, scheduler_state) - saves on cpu (to save gpu memory)
def save_ckpt(device, checkpoint_path, model, optimizer, scheduler=None):
    # transfer model to cpu
    model = model.to('cpu')
    # prepare dicts for saving
    save_dict = {'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict()}
    if scheduler is not None:
        save_dict['scheduler_state_dict'] = scheduler.state_dict()
    torch.save(save_dict, checkpoint_path)
    # load model back on original device 
    model = model.to(device)
        

# convert tensor to img
def to_img(x):
    x = 0.5 * x + 0.5 # transform img from range [-1, 1] -> [0, 1]
    x = x.clamp(0, 1) # clamp img to be strictly in [-1, 1]
    x = x.permute(0,2,3,1) # [b,c,h,w] -> [b,h,w,c]
    return x 

# function to save a generated img
def save_img_generated(x_g, save_path):
    gen_img = x_g.detach().cpu().numpy()
    gen_img = np.uint8( gen_img * 255 )
    # bgr to rgb 
    gen_img = gen_img[:, :, ::-1]
    cv2.imwrite(save_path, gen_img)
        

def sample_euler(net, sample_shape, sample_steps, sample_caption_emb, default_caption_emb, cfg_scale, t_eps=1e-3):
    x = torch.randn(sample_shape, device=device)

    t_start = 1  
    t_end = 0
    dt = (t_end - t_start) / sample_steps 
    ts = torch.linspace(t_start, t_end, sample_steps, device=device)

    for t in ts[1:]:

        t = t.repeat(sample_shape[0])
        vf_cond = net(x, t, sample_caption_emb)
        vf_uncond = net(x, t, default_caption_emb)
        vf = cfg_scale * vf_cond + (1 - cfg_scale) * vf_uncond 
        x = x + vf * dt 

    return x 



### main
if __name__ == '__main__':
    # hyperparams for vqvae (FSQ_Transformer)
    num_quantized_values = [7, 5, 5, 5, 5] # L in fsq paper
    latent_dim = len(num_quantized_values)
    img_size = 28 # mnist
    img_channels = 1
    img_shape = torch.tensor([img_channels, img_size, img_size])
    resize_shape = (img_size, img_size)
    img_latent_dim = latent_dim # as used in the pretrained VQVAE 

    patch_size = 4 # as required by the pretrained FSQ_Transformer
    assert img_size % patch_size == 0
    patch_dim = img_channels * (patch_size**2)
    seq_len = (img_size // patch_size) ** 2 # equal to num latents per item
    
    # hyperparams for FSQ Transformer
    d_model_fsq = patch_dim * 4
    n_heads_fsq = 8
    assert d_model_fsq % n_heads_fsq == 0
    d_k_fsq = d_model_fsq // n_heads_fsq 
    d_v_fsq = d_k_fsq 
    n_layers_fsq = 6
    d_ff_fsq = d_model_fsq * 4
    dropout_fsq = 0.1

    # hyperparams for custom decoder (DPCT)
    d_model_dpct = 512 # latent_dim * 64
    n_heads_dpct = 8
    assert d_model_dpct % n_heads_dpct == 0
    d_k_dpct = d_model_dpct // n_heads_dpct 
    d_v_dpct = d_k_dpct 
    n_layers_dpct = 6
    d_ff_dpct = d_model_dpct * 4
    dropout_dpct = 0.1

    d_model_t5 = 768 # d_model for T5 (required for image latents projection)
    max_seq_len_t5 = 512 # required to init T5 Tokenizer


    # hyperparams for flow matching 


    n_samples = 16 
    sample_steps = 100
    default_label = -1

    num_train_steps_per_epoch = 59
    num_epochs = 100
    total_train_steps = num_train_steps_per_epoch * num_epochs
    train_steps_done = num_train_steps_per_epoch * 0
    lr = 1e-4 # 3e-4 
    batch_size = 512 * 2
    random_seed = 10
    sample_freq = int(total_train_steps / 100)
    model_save_freq = int(total_train_steps / 5)
    plot_freq = model_save_freq
    p_uncond = 0.1 # for cfg
    cfg_scale = 2.5
    resume_training_from_ckpt = False       

    hyperparam_dict = {}
    hyperparam_dict['lr'] = lr
    hyperparam_dict['batch'] = batch_size
    hyperparam_dict['dmodel'] = d_model_dpct
    hyperparam_dict['nheads'] = n_heads_dpct
    hyperparam_dict['nlayers'] = n_layers_dpct
    hyperparam_dict['dropout'] = dropout_dpct
    hyperparam_dict['pUncond'] = p_uncond
    hyperparam_dict['cfgScale'] = cfg_scale

    hyperparam_str = ''
    for k,v in hyperparam_dict.items():
        hyperparam_str += '|' + k + ':' + str(v) 

    save_folder = './generated_sd3_fsq_DiT_rotary_cfg_mnist_defaultCond_CondT5' + hyperparam_str
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # vqvae ckpt path 
    vqvae_ckpt_path = '/home/vivswan/experiments/fsq/ckpts/FSQ_Transformer_mnist|patchSize=4.pt' # path to pretrained vqvae 

    # fm net save ckpt path
    net_ckpt_path = './ckpts/sd3_fsq_DiT_rotary_cfg_mnist_defaultCond_CondT5' + hyperparam_str + '.pt'

    # set random seed
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    # device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # load img dataset
    dataloader = mnist_dl(img_size, batch_size)

    # load pretrained VQVAE in eval mode 
    # init transformer encoder
    encoder_transformer = init_transformer(patch_dim, seq_len, d_model_fsq, d_k_fsq, d_v_fsq, n_heads_fsq, n_layers_fsq, d_ff_fsq, dropout_fsq, latent_dim, device)
    # init transformer decoder
    decoder_transformer = init_transformer(latent_dim, seq_len, d_model_fsq, d_k_fsq, d_v_fsq, n_heads_fsq, n_layers_fsq, d_ff_fsq, dropout_fsq, patch_dim, device)
    # init FSQ_Transformer 
    vqvae_model = FSQ_Transformer(device, num_quantized_values, encoder_transformer, decoder_transformer, seq_len).to(device)
    vqvae_model = load_ckpt(vqvae_ckpt_path, vqvae_model, device=device, mode='eval')

    # init T5 tokenizer and transformer model
    t5_tokenizer = T5Tokenizer.from_pretrained('t5-base', model_max_length=max_seq_len_t5)
    t5_model = T5ForConditionalGeneration.from_pretrained('t5-base').to(device)

    # delete t5_decoder to save ram 
    del t5_model.decoder 


    # init custom decoder (DPCT)
    # max_seq_len_dpct = seq_len * 2 + 1 # [t, x_noised, x_denoised]
    max_seq_len_dpct = seq_len + 1 # [t, x_noised]
    condition_dim = d_model_t5 # 1 # mnist label 
    net = init_dpct(max_seq_len_dpct, seq_len, d_model_dpct, latent_dim, condition_dim, d_k_dpct, d_v_dpct, n_heads_dpct, n_layers_dpct, d_ff_dpct, dropout_dpct, device).to(device)

    # freeze vqvae, t5_encoder and ema_net
    freeze(vqvae_model)
    freeze(t5_model.encoder)

    # optimizer and loss criterion
    optimizer = torch.optim.AdamW(params=net.parameters(), lr=lr)

    # load ckpt
    if resume_training_from_ckpt:
        net, optimizer = load_ckpt(net_ckpt_path, net, optimizer, device=device, mode='train')

    # train

    train_step = train_steps_done
    epoch = 0
    ema_losses = []
    criterion = nn.MSELoss(reduction='none') # NOTE that reduction=None is necessary so that we can apply weighing factor lambda

    # get default label embedding 
    default_label_tokens_dict = t5_tokenizer([str(default_label)], return_tensors='pt', padding=True, truncation=True)
    default_label_tokens_dict = default_label_tokens_dict.to(device)
    with torch.no_grad():
        default_label_emb = t5_model.encoder(input_ids=default_label_tokens_dict.input_ids, attention_mask=default_label_tokens_dict.attention_mask).last_hidden_state # shape: [1, cap_seqlen, d_model_t5]

    pbar = tqdm(total=num_epochs)
    while epoch < num_epochs:

        # fetch minibatch
        pbar2 = tqdm(dataloader)
        for imgs, labels in pbar2:

            imgs = imgs.to(device)

            # tokenize labels
            cap_list = labels.tolist()
            cap_list = [str(x) for x in cap_list]
            cap_tokens_dict = t5_tokenizer(cap_list, return_tensors='pt', padding=True, truncation=True)
            cap_tokens_dict = cap_tokens_dict.to(device)

            with torch.no_grad():
                # convert img to sequence of patches
                x = img_to_patch_seq(imgs, patch_size, seq_len) # x.shape: [b, seq_len, patch_dim]
                # obtain img latent embeddings using pre-trained VQVAE
                z_e = vqvae_model.encode(x) # z_e.shape: [b, seq_len,  img_latent_dim]
                img_latents, _, _, _, _, target_idx = vqvae_model.quantize(z_e) # img_latents.shape: [b * img_latent_seqlen, img_latent_dim]
                img_latents = img_latents.view(x.shape[0], -1, z_e.shape[-1]) # img_latents.shape: [b, img_latent_seqlen, img_latent_dim]

                # extract cap tokens and attn_mask from cap_tokens_dict
                cap_tokens, cap_attn_mask = cap_tokens_dict.input_ids, cap_tokens_dict.attention_mask
                # feed cap_tokens to t5 encoder to get encoder output
                enc_out = t5_model.encoder(input_ids=cap_tokens, attention_mask=cap_attn_mask).last_hidden_state # enc_out.shape: [batch_size, cap_seqlen, d_model_t5]

            x = img_latents 
            # y = labels.unsqueeze(-1).unsqueeze(-1).float().to(device) # shape: [b, 1, 1]
            y = enc_out 

            # for sampling 
            sample_caption_emb = y[:1] # NOTE that we sample one class label but generate n_sample imgs for that label
            sample_caption_emb = sample_caption_emb.expand(n_samples, -1, -1)

            # set all labels to default label with prob p_uncond
            if np.random.rand() < p_uncond: 
                y = torch.ones_like(y) * default_label_emb


            # sample time using logit-normal(0, 1)
            k_n = torch.randn(x.shape[0]).to(device)
            t_n = torch.sigmoid(k_n)
            t_n_xshape = expand_dims_to_match(t_n, x)
            
            # get corresponding noised data points
            # using p_simple = gaussian(0, I_d)
            # alpha = 1-t; beta = t
            z = torch.randn_like(x)
            x_n = t_n_xshape * z + (1 - t_n_xshape) * x 

            # get vector fields 
            target_vf = z - x 
            pred_vf = net(x_n, t_n, y)
            
            # calculate loss 
            loss = criterion(pred_vf, target_vf)
            loss = loss.mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # update ema_losses (for plotting)
            if ema_losses == []:
                prev_loss = loss.item()
            else:
                prev_loss = ema_losses[-1]
            curr_loss = prev_loss * 0.9 + loss.item() * 0.1
            ema_losses.append(curr_loss)

            train_step += 1
            pbar2.update(1)
            pbar2.set_description('loss:{:.6f}'.format(ema_losses[-1]))

            # save ckpt 
            if train_step % model_save_freq == 0:
                save_ckpt(device, net_ckpt_path, net, optimizer)

            # sample
            if train_step % sample_freq == 0:
                
                net.eval()

                # sample points - equivalent to just evaluating the consistency function
                with torch.no_grad():

                    sample_caption_string = cap_list[0]
                    # sample_caption_string = sample_caption_emb[0].squeeze().int().item()

                    default_caption_emb = torch.ones_like(sample_caption_emb) * default_label_emb

                    sample_shape = x[:n_samples].shape # since we want to sample 'n_sample' points

                    sampled_img_latents = sample_euler(net, sample_shape, sample_steps, sample_caption_emb, default_caption_emb, cfg_scale)

                    # decode img latents to pixels using vqvae decoder
                    sampled_img_latents = sampled_img_latents.flatten(start_dim=0, end_dim=1) # [b * img_latent_seqlen, img_latent_dim]
                    sampled_img_latents, _, _, _, _, _ = vqvae_model.quantize(sampled_img_latents) # quantize sampled img latents - since the img latents sampled from the consistency model might not exactly match with vqvae codebook vectors despite being trained to do so
                    gen_img_patch_seq = vqvae_model.decode(sampled_img_latents)

                    # convert patch sequence to img 
                    gen_imgs = patch_seq_to_img(gen_img_patch_seq, patch_size, img_channels) # [b,c,h,w]

                    # gen_imgs = to_img(gen_imgs.data) #  [b,h,w,c]
                    # gen_img = gen_img.squeeze(0) # [h,w,c]
                    # # save img
                    # save_img_name = 'trainStep=' + str(train_step) + '_caption=' + sample_caption_string + '.png'
                    # save_path = save_folder + '/' + save_img_name
                    # save_img_generated(gen_img, save_path)

                    gen_imgs = (gen_imgs * 0.5 + 0.5).clamp(0,1)
                    grid = make_grid(gen_imgs, nrow=4)
                    save_image(grid, f"{save_folder}/trainStep={train_step}_caption={sample_caption_string}.png")

                net.train()

            if train_step % plot_freq == 0:
                # plot losses 
                plt.figure()
                l = int( len(ema_losses) / 2 ) # for clipping first half
                plt.plot(ema_losses[l:])
                plt.title('final_loss:{:.6f}'.format(ema_losses[-1]))
                plt.savefig(save_folder + f'/loss_trainStep={train_step}.png' )

        epoch += 1
        pbar.update(1)
        pbar2.close()


    pbar.close()
