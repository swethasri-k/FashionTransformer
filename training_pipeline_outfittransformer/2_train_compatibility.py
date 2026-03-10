#importing requires libraries and modules
import json
import logging
import os
import pathlib
import sys
from argparse import ArgumentParser
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

from ..data import collate_fn
from ..data.datasets import polyvore
from ..evaluation.metrics import compute_cp_scores
from ..models.load import load_model
from ..utils.logger import get_logger
from ..utils.loss import FocalLoss

#Set all required directory paths
SRC_DIR = pathlib.Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = SRC_DIR / 'checkpoints'
RESULT_DIR = SRC_DIR / 'results'
LOGS_DIR = SRC_DIR / 'logs'
os.environ["TOKENIZERS_PARALLELISM"] = "false"

#checking folders exist or not , if not exist creating new one
for d in [CHECKPOINT_DIR, RESULT_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

#arguments that can be passed from command line , if not given anything default is used
def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--model_type', type=str, choices=['original', 'clip'], default='clip')
    parser.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    parser.add_argument('--polyvore_type', type=str, choices=['nondisjoint', 'disjoint'], default='nondisjoint')
    parser.add_argument('--batch_sz_per_gpu', type=int, default=512)
    parser.add_argument('--n_workers_per_gpu', type=int, default=4)
    parser.add_argument('--n_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--accumulation_steps', type=int, default=4)
    parser.add_argument('--wandb_key', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--project_name', type=str, default=None)
    parser.add_argument('--demo', action='store_true')
    return parser.parse_args()


#Data loader set up
def setup_dataloaders(args):
    #Load meta data and item embeddings of polyvore dataset
    metadata = polyvore.load_metadata(args.polyvore_dir)
    embedding_dict = polyvore.load_embedding_dict(args.polyvore_dir)
    
    train = polyvore.PolyvoreCompatibilityDataset(
        dataset_dir=args.polyvore_dir, dataset_type=args.polyvore_type,
        dataset_split='train', metadata=metadata, load_image=False, embedding_dict=embedding_dict
    )
    valid = polyvore.PolyvoreCompatibilityDataset(
        dataset_dir=args.polyvore_dir, dataset_type=args.polyvore_type,
        dataset_split='valid', metadata=metadata, load_image=False, embedding_dict=embedding_dict
    )
    #loading the data sets for train and valid
    train_dataloader = DataLoader(
        train, batch_size=args.batch_sz_per_gpu, shuffle=True,
        num_workers=args.n_workers_per_gpu, collate_fn=collate_fn.cp_collate_fn
    )
    valid_dataloader = DataLoader(
        valid, batch_size=args.batch_sz_per_gpu, shuffle=False,
        num_workers=args.n_workers_per_gpu, collate_fn=collate_fn.cp_collate_fn
    )

    return train_dataloader, valid_dataloader



def run_step(dataloader, model, loss_fn, optimizer, scheduler, scaler, args, epoch, is_train, logger, wandb_run):
    #selecting the train or valid step
    mode = "Train" if is_train else "Valid"
    model.train() if is_train else model.eval()
    pbar = tqdm(dataloader, desc=f'{mode} Epoch {epoch+1}/{args.n_epochs}')

    total_loss, all_preds, all_labels = 0.0, [], []
    #Iterating through each batch 
    for i, batch in enumerate(pbar):
        if args.demo and i > 2:
            break

        queries = batch['query']
        labels = torch.tensor(batch['label'], dtype=torch.float32).cuda()
        #Enabling the gradients if mode is train
        #here we use precomputed embeddings 
        with torch.set_grad_enabled(is_train):
            #in forwad pass compute predictions
            preds = model(queries, use_precomputed_embedding=True).squeeze(1)
            loss = loss_fn(y_true=labels, y_prob=preds) / args.accumulation_steps
            #if training mode compute loss and do backpropogation
            if is_train:
                loss.backward()
                if (i + 1) % args.accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    scheduler.step()

        #computing the loss and predictions after each epoch of training
        total_loss += loss.item() * args.accumulation_steps / len(dataloader)
        all_preds.append(preds.detach())
        all_labels.append(labels.detach())

        #evaluation metrics computation
        metrics = compute_cp_scores(all_preds[-1], all_labels[-1])
        logs = {
            'loss': loss.item() * args.accumulation_steps,
            'steps': len(pbar) * epoch + i,
            'lr': scheduler.get_last_lr()[0] if is_train else args.lr,
            **metrics
        }
        pbar.set_postfix(**logs)

        if args.wandb_key:
            logs = {f'{mode.lower()}_{k}': v for k, v in logs.items()}
            wandb_run.log(logs)
    
    #all metrics concatenated to return to main
    all_preds = torch.cat(all_preds).cuda()
    all_labels = torch.cat(all_labels).cuda()
    final_metrics = compute_cp_scores(all_preds, all_labels)
    final_metrics[f'{mode.lower()}_loss'] = total_loss

    logger.info(f'{mode} Epoch {epoch+1} completed: {final_metrics}')
    return final_metrics


#main Training function
def train(rank: int, world_size: int, args: any, wandb_run: Optional[wandb.sdk.wandb_run.Run] = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    project_name = f'compatibility_{args.model_type}_{args.project_name or wandb_run.name if wandb_run else "test"}'
    logger = get_logger(project_name, LOGS_DIR, rank)
    logger.info("Logger initialized.")

    #Data loader
    train_loader, valid_loader = setup_dataloaders(args)
    logger.info("DataLoaders ready.")
   
    #loading the model and moving it to cpu/gpu as available
    model = load_model(model_type=args.model_type, checkpoint=args.checkpoint).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.n_epochs,
        steps_per_epoch=len(train_loader) // args.accumulation_steps,
        pct_start=0.3, anneal_strategy='cos', div_factor=25, final_div_factor=1e4
    )

    #loss function instance
    loss_fn = FocalLoss(alpha=0.5, gamma=2)
    scaler = None  
    
    #training loop 
    for epoch in range(args.n_epochs):
        train_metrics = run_step(train_loader, model, loss_fn, optimizer, scheduler, scaler, args, epoch, True, logger, wandb_run)
        valid_metrics = run_step(valid_loader, model, loss_fn, optimizer, scheduler, scaler, args, epoch, False, logger, wandb_run)

        #directory to save check points
        ckpt_dir = CHECKPOINT_DIR / project_name
        ckpt_dir.mkdir(exist_ok=True, parents=True)
        ckpt_path = ckpt_dir / f'epoch_{epoch+1}.pth'
        torch.save({'model': model.state_dict()}, ckpt_path)

        with open(ckpt_dir / f'epoch_{epoch+1}_score.json', 'w') as f:
            json.dump({**train_metrics, **valid_metrics}, f, indent=4)

        logger.info(f"Checkpoint saved at {ckpt_path}")

        model.load_state_dict(torch.load(ckpt_path, map_location=device)['model'])


#main function 
if __name__ == '__main__':
    args = parse_args()
    #Assuming a single process seted world_size=1
    args.world_size = 1
    rank = 0

    wandb_run = None
    if args.wandb_key:
        wandb.login(key=args.wandb_key)
        wandb_run = wandb.init(project='outfit-transformer-cp', config=vars(args))
    #training process started
    train(rank=0, world_size=1, args=args, wandb_run=wandb_run)
