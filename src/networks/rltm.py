import logging
from src.config.config import Config as cfg
from src.networks.decoder_network import DecoderNetwork
from src.datasets.dataset import get_datapipe

logger = logging.getLogger(__name__)


class RLTM:
    def __init__(self, pickle_name=cfg.pickle_name):
        self.model = DecoderNetwork()
        self.train_dataset = get_datapipe(pickle_name, 'train', 
                                          frozen_embeddings=cfg.frozen_embeddings,
                                          sbert_model=cfg.SBERT_MODEL,
                                          hugface_model=cfg.HUGFACE_MODEL,
                                          max_length=cfg.max_length)   
