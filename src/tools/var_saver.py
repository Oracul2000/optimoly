import pickle
from src.config import cfg


def save_var(var, name):
    with open(f'./storage/{cfg.data.interval}/{name}.pkl', 'wb') as f:
        pickle.dump(var, f)
        
def load_var(name):
    with open(f'./storage/{cfg.data.interval}/{name}.pkl', 'rb') as f:
        var = pickle.load(f)
        return var