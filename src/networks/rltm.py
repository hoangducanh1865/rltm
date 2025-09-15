import random
import logging
import numpy as np
import torch
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm
from src.utils.utils import get_scheduler, step_scheduler
from src.config.config import Config as cfg
from src.networks.decoder_network import DecoderNetwork
from src.datasets.dataset import get_datapipe

logger = logging.getLogger(__name__)


class RLTM:
    def __init__(self, pickle_name=cfg.pickle_name):
        self.model = DecoderNetwork(cfg)
        self.train_dataset = get_datapipe(pickle_name, 'train', 
                                          frozen_embeddings=cfg.frozen_embeddings,
                                          sbert_model=cfg.SBERT_MODEL,
                                          hugface_model=cfg.HUGFACE_MODEL,
                                          max_length=cfg.max_length)   

    def __train_minibatch(self, model, batch, device, epoch, it):
        """Train a single minibatch and return output dict."""
        with torch.set_grad_enabled(True):
            # move batch tensors to device if dict
            if isinstance(batch, dict):
                batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            output_dict = model(batch)
            loss = output_dict['loss']
                
            return loss
    
    def __train_epoch(self, model, optimizer, scheduler, device, epoch):
        """Train one complete epoch and return output dict."""
        model.train(True)
        data = self.train_dataset 

        if data is None:
            return None
        
        if cfg.deterministic_dataloader:
            def seed_worker(worker_id):
                worker_seed = torch.initial_seed() % 2 ** 32
                np.random.seed(worker_seed)
                random.seed(worker_seed)

            generator = torch.Generator()
            generator.manual_seed(cfg.seed)
            worker_init_fn = seed_worker
        else:
            worker_init_fn = None
            generator = None

        loader = DataLoader(data, pin_memory=False,
                            batch_size=cfg.batch_size,
                            num_workers=cfg.num_workers,
                            worker_init_fn=worker_init_fn,
                            generator=generator)

        losses = []
        pbar = tqdm(enumerate(loader), total=len(loader))
        for it, batch in pbar:
            loss = self.__train_minibatch(model, batch, device, epoch, it)
            losses.append(loss.item())

            model.zero_grad()
            loss.backward()
            if cfg.grad_norm_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_norm_clip)
            optimizer.step()

            lr = optimizer.param_groups[0]['lr']
            pbar.set_description(f"epoch {epoch} iter {it}: train loss {loss.item():.5f}. lr {lr:e}")

        if cfg.lr_decay:
            step_scheduler(scheduler)
    
    def fit(self):
        """Main training loop for local model."""
        model = self.model
        device = torch.device(cfg.DEVICE)
        model = model.to(device)

        optimizer = model.configure_optimizers()
        scheduler = None
        if cfg.lr_decay:
            scheduler = get_scheduler(optimizer)

        for epoch in range(cfg.max_epochs):
            self.__train_epoch(model, optimizer, scheduler, device, epoch)
    