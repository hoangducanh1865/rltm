import random
import logging
import numpy as np
import torch
from torch.utils.data.dataloader import DataLoader
from tqdm import tqdm
from src.utils.utils import get_scheduler, step_scheduler
from src.config.config import Config as cfg
from src.trainer.trainer import Trainer

logger = logging.getLogger(__name__)

class FederatedTrainer(Trainer):
    def __init__(self, model, federated_client):
        super().__init__(model)
        self.federated_client = federated_client
        
    def __train_minibatch_federated(self, batch, epoch, it):
        """Train a single minibatch with federated learning"""
        with torch.set_grad_enabled(True):
            # Move batch tensors to device if dict
            if isinstance(batch, dict):
                batch = {k: (v.to(cfg.DEVICE) if torch.is_tensor(v) else v) for k, v in batch.items()}
            
            # Forward pass
            output_dict = self.model(batch)
            loss = output_dict['loss']
            
            # Clear gradients
            self.model.zero_grad()
            
            # Backward pass to compute gradients
            loss.backward()
            
            # Get gradients from model parameters
            gradients = {}
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    gradients[name] = param.grad.clone()
            
            # Send gradients to server
            logger.info(f"Client {self.federated_client.client_id}: Sending gradients for epoch {epoch}, iteration {it}")
            success, all_received = self.federated_client.send_gradients(gradients, epoch, it)
            
            if not success:
                logger.error(f"Failed to send gradients for epoch {epoch}, iteration {it}")
                return loss
            
            # Always wait for aggregated gradients (this ensures synchronization)
            logger.info(f"Client {self.federated_client.client_id}: Waiting for aggregated gradients for epoch {epoch}, iteration {it}")
            aggregated_gradients = self.federated_client.get_aggregated_gradients(epoch, it)
            
            if aggregated_gradients is not None:
                logger.info(f"Client {self.federated_client.client_id}: Received aggregated gradients for epoch {epoch}, iteration {it}")
                # Replace local gradients with aggregated gradients
                for name, param in self.model.named_parameters():
                    if name in aggregated_gradients:
                        param.grad = aggregated_gradients[name].to(param.device)
            else:
                logger.error(f"Failed to get aggregated gradients for epoch {epoch}, iteration {it}")
            
            return loss
    
    def __train_epoch_federated(self, optimizer, scheduler, epoch):
        """Train one complete epoch with federated learning"""
        self.model.train(True)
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
            loss = self.__train_minibatch_federated(batch, epoch, it)
            losses.append(loss.item())
            
            # Apply gradient clipping if specified
            if cfg.grad_norm_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_norm_clip)
                
            # Update model parameters
            optimizer.step()

            lr = optimizer.param_groups[0]['lr']
            client_id = self.federated_client.client_id
            pbar.set_description(f"Client {client_id} - epoch {epoch} iter {it}: train loss {loss.item():.5f}. lr {lr:e}")

        if cfg.lr_decay:
            step_scheduler(scheduler)
    
    def fit(self):
        """Fit the model using federated learning"""
        optimizer = self.model.configure_optimizers()
        scheduler = None
        if cfg.lr_decay:
            scheduler = get_scheduler(optimizer)

        print(f"Client {self.federated_client.client_id}: Starting federated training for {cfg.max_epochs} epochs")
        
        for epoch in range(cfg.max_epochs):
            print(f"Client {self.federated_client.client_id}: Starting epoch {epoch}")
            self.__train_epoch_federated(optimizer, scheduler, epoch)
            
        print(f"Client {self.federated_client.client_id}: Training completed!")
