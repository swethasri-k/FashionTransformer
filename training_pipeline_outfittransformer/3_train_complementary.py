# Keep all imports unchanged except remove torch.distributed/torch.multiprocessing
import json
import logging
import os
import pathlib
import sys
from argparse import ArgumentParser
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb

from ..data import collate_fn
from ..data.datasets import polyvore
from ..evaluation.metrics import compute_cir_scores
from ..models.load import load_model
from ..utils.logger import get_logger
from ..utils.loss import InBatchTripletMarginLoss
from ..utils.utils import seed_everything

SRC_DIR = pathlib.Path(__file__).parent.parent.parent.absolute()
CHECKPOINT_DIR = SRC_DIR / 'checkpoints'
RESULT_DIR = SRC_DIR / 'results'
LOGS_DIR = SRC_DIR / 'logs'
os.environ["TOKENIZERS_PARALLELISM"] = "false"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

def parse_args():
    parser = ArgumentParser()
    parser.add_argument('--model_type', type=str, choices=['original', 'clip'], default='clip')
    parser.add_argument('--polyvore_dir', type=str, default='./datasets/polyvore')
    parser.add_argument('--polyvore_type', type=str, choices=['nondisjoint', 'disjoint'], default='nondisjoint')
    parser.add_argument('--batch_sz_per_gpu', type=int, default=64)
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


def setup_dataloaders(args):
    metadata = polyvore.load_metadata(args.polyvore_dir)
    embedding_dict = polyvore.load_embedding_dict(args.polyvore_dir)
    
    train = polyvore.PolyvoreTripletDataset(
        dataset_dir=args.polyvore_dir, dataset_type=args.polyvore_type,
        dataset_split='train', metadata=metadata, embedding_dict=embedding_dict
    )
    valid = polyvore.PolyvoreFillInTheBlankDataset(
        dataset_dir=args.polyvore_dir, dataset_type=args.polyvore_type,
        dataset_split='valid', metadata=metadata, embedding_dict=embedding_dict
    )

    train_dataloader = DataLoader(
        dataset=train, batch_size=args.batch_sz_per_gpu, shuffle=True,
        num_workers=args.n_workers_per_gpu, collate_fn=collate_fn.triplet_collate_fn
    )
    valid_dataloader = DataLoader(
        dataset=valid, batch_size=args.batch_sz_per_gpu, shuffle=False,
        num_workers=args.n_workers_per_gpu, collate_fn=collate_fn.fitb_collate_fn
    )
    return train_dataloader, valid_dataloader


def train_step(args, epoch, logger, wandb_run, model, optimizer, scheduler, loss_fn, dataloader):
    model.train()
    pbar = tqdm(dataloader, desc=f'Train Epoch {epoch+1}/{args.n_epochs}')
    
    device = next(model.parameters()).device
    all_loss, all_preds, all_labels = 0.0, [], []

    for i, data in enumerate(pbar):
        if args.demo and i > 2:
            break
        #use precomputed embeddings for query and answer
        q_emb = model(data['query'], use_precomputed_embedding=True)
        a_emb = model(data['answer'], use_precomputed_embedding=True)
        
        #computing loss
        loss = loss_fn(q_emb, a_emb) / args.accumulation_steps
        loss.backward()

        if (i + 1) % args.accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        dists = torch.cdist(q_emb, a_emb, p=2)
        preds = torch.argmin(dists, dim=1)
        labels = torch.arange(len(preds), device=device)

        all_loss += loss.item() * args.accumulation_steps / len(dataloader)
        all_preds.append(preds.detach())
        all_labels.append(labels.detach())

        score = compute_cir_scores(preds, labels)
        logs = {
            'loss': loss.item() * args.accumulation_steps,
            'steps': len(pbar) * epoch + i,
            'lr': scheduler.get_last_lr()[0],
            **score
        }
        pbar.set_postfix(**logs)

        if args.wandb_key:
            wandb_run.log({f'train_{k}': v for k, v in logs.items()})
    
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    output = {'train_loss': all_loss, **{f'train_{k}': v for k, v in compute_cir_scores(all_preds, all_labels).items()}}
    logger.info(f'Train Epoch {epoch+1}: {output}')
    return output


@torch.no_grad()
def valid_step(args, epoch, logger, wandb_run, model, loss_fn, dataloader):
    model.eval()
    pbar = tqdm(dataloader, desc=f'Valid Epoch {epoch+1}/{args.n_epochs}')

    device = next(model.parameters()).device
    all_preds, all_labels = [], []

    for i, data in enumerate(pbar):
        if args.demo and i > 2:
            break

        #generate embeddings for query
        q_emb = model(data['query'], use_precomputed_embedding=True).unsqueeze(1)
        c_emb = model(sum(data['candidates'], []), use_precomputed_embedding=True)
        c_emb = c_emb.view(-1, 4, c_emb.shape[1])

        #compute distance between emebddings and query and determine smallest distance query
        dists = torch.norm(q_emb - c_emb, dim=-1)
        preds = torch.argmin(dists, dim=-1)
        labels = torch.tensor(data['label'], device=device)

        all_preds.append(preds)
        all_labels.append(labels)

        score = compute_cir_scores(preds, labels)
        pbar.set_postfix(**score)
        if args.wandb_key:
            wandb_run.log({f'valid_{k}': v for k, v in score.items()})

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    output = {f'valid_{k}': v for k, v in compute_cir_scores(all_preds, all_labels).items()}
    logger.info(f'Valid Epoch {epoch+1}: {output}')
    return output


def train_main(args, wandb_run=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger = get_logger(f'complementary_{args.model_type}_{args.project_name or "run"}', LOGS_DIR, rank=0)
    train_loader, valid_loader = setup_dataloaders(args)
    model = load_model(model_type=args.model_type, checkpoint=args.checkpoint).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.n_epochs,
        steps_per_epoch=int(len(train_loader) / args.accumulation_steps),
        pct_start=0.3, anneal_strategy='cos', div_factor=25, final_div_factor=1e4
    )

    #Initialize the loss function used for triplet margin loss
    loss_fn = InBatchTripletMarginLoss(margin=2.0, reduction='mean')

    for epoch in range(args.n_epochs):
        train_logs = train_step(args, epoch, logger, wandb_run, model, optimizer, scheduler, loss_fn, train_loader)
        valid_logs = valid_step(args, epoch, logger, wandb_run, model, loss_fn, valid_loader)

        checkpoint_dir = CHECKPOINT_DIR / f'{args.project_name or "default"}'
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_path = checkpoint_dir / f'epoch_{epoch+1}.pth'
        torch.save({'config': model.cfg.__dict__, 'model': model.state_dict()}, ckpt_path)

        with open(checkpoint_dir / f'epoch_{epoch+1}_score.json', 'w') as f:
            json.dump({**train_logs, **valid_logs}, f, indent=4)

        logger.info(f'Checkpoint saved at {ckpt_path}')


if __name__ == '__main__':
    args = parse_args()
    seed_everything(args.seed)

    if args.wandb_key:
        wandb.login(key=args.wandb_key)
        wandb_run = wandb.init(project='outfit-transformer-cir', config=args.__dict__)
    else:
        wandb_run = None

    train_main(args, wandb_run)
