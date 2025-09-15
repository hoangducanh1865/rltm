import torch
import torch.nn as nn
import pickle


class Config:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # TRAINING CONFIGURATION
    # Distributed data parallel
    master_address = 'localhost'
    master_port = '12355'
    
    # Choose backend based on DEVICE
    backend = 'nccl' if DEVICE == 'cuda' else 'gloo'
    torch_distributed_debug = 'OFF'
    find_unused_parameters = False
    
    # Optimizer
    learning_rate = 3e-4
    betas = (0.9, 0.999)
    
    # Weight decay (on whitelist; not on blacklist)
    weight_decay = 0.01
    whitelist_weight_modules = (nn.Linear,)
    blacklist_weight_modules = (nn.LayerNorm, nn.Embedding)
    whitelist_weight_names = ()
    blacklist_weight_names = ('prior_mean', 'prior_variance', 'beta')
    
    # Dataloader
    batch_size = 1024
    num_workers = 0
    deterministic_dataloader = False
    seed = 0
    
    # Training
    max_epochs = 1000
    grad_norm_clip = 1.0
    lr_decay = True
    ckpt_path = 'data/output_models/ckpt'
    experiment_name = '20newsgroups_mwl3'
    experiment_num = 0
    check_experiment_path = True
    save_outputs = False
    save_pickle_every = 0
    
    
    # MODEL CONFIGURATION
    n_components = 20  # Number of topics
    
    # Decoder network
    input_size = 2000  # Vocabulary size
    input_type = 'bert'
    decoder_dropout = 0.2  # policy / theta dropout
    initialization = 'normal'
    normalization = 'layer'
    affine = False
    loss_type = 'rl'
    lda_type = 'prodlda'
    theta_softmax = False
    
    # Inference network
    frozen_embeddings = True
    max_length = 256
    hiddens = (128, 128)
    activation = nn.GELU()
    inference_dropout = 0.2
    parameter_noise = False
    
    # Other
    prior = 'laplace'
    trainable_prior = True
    kl_mult = 1.0
    entropy_mult = 0.0
    topk = [10]
    pickle_name = 'data/preprocessed_datasets/20newsgroups_mwl3'  # Don't include ".pkl"
    with open(f'{pickle_name}.pkl', 'rb') as handle:
        dataset_save_dict = pickle.load(handle)
    sparse_corpus_bow = dataset_save_dict['sparse_corpus_bow']

    # DATA PATHS
    TWEETS_RAW_PATH = 'data/raw_datasets/Tweet.txt'
    TWEETS_PICKLE_PATH = 'data/preprocessed_datasets/tweets2011'
    STACKOVERFLOW_RAW_PATH = 'dataraw_datasets/StackOverflow.txt'
    STACKOVERFLOW_PICKLE_PATH = 'data/preprocessed_datasets/stackoverflow'
    GOGLENEWS_RAW_PATH = 'data/raw_datasets/GoogleNews.txt'
    GOGLENEWS_PICKLE_PATH = 'data/preprocessed_datasets/googlenews'
    NYT_RAW_PATH = 'data/raw_datasets/NYT.txt'
    NYT_PICKLE_PATH = 'data/preprocessed_datasets/nyt'
    DBPEDIA_RAW_PATH = 'data/raw_datasets/dbpedia_sample_abstract_20k_unprep.txt'
    DBPEDIA_PICKLE_PATH = 'data/preprocessed_datasets/wiki20k'
    
    CONTRASTIVE_DATASETS = ['20ng', 'wiki', 'imdb']
    CONTRASTIVE_PICKLE_PREFIX = 'data/preprocessed_datasets/contrastive_'
    NTM_DATASETS = ['20news', 'snippets', 'w2e', 'w2e_text']
    NTM_RAW_PREFIX = 'data/raw_datasets/'
    NTM_PICKLE_PREFIX = 'data/preprocessed_datasets/ntm_'
    TWENTYNEWSGROUPS_PICKLE_PREFIX = 'data/preprocessed_datasets/20newsgroups'

    # EMBEDDING MODEL
    # Version 0
    SBERT_MODEL = 'all-MiniLM-L6-v2'
    HUGFACE_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
    BERT_SIZE = 384
    
    # Version 1
    '''SBERT_MODEL = 'sentence-transformers/all-mpnet-base-v2'
    HUGFACE_MODEL = 'sentence-transformers/all-mpnet-base-v2'
    BERT_SIZE = 768'''
