from src.models.convo_v1.train import *
from src.tools.var_saver import *
from src.config import cfg


X_TRAIN = 'X_train'
X_TEST = 'X_test'
Y_TRAIN = 'y_train'
Y_TEST = 'y_test'
DF = 'df'
TRAIN_DF = 'train_df'
FUND_MEAN = 'fund_mean'
FUND_STD = 'fund_std'


if __name__ == '__main__':
    X_train = load_var(f'{X_TRAIN}')
    y_train = load_var(f'{Y_TRAIN}')
    X_test = load_var(f'{X_TEST}')
    y_test = load_var(f'{Y_TEST}')
    fund_mean = load_var(f'{FUND_MEAN}')
    fund_std = load_var(f'{FUND_STD}')
    df = load_var(f'{DF}')
    print(y_train[y_train == 1].shape)
    print(y_train.shape)
    
    ct = CryptoTrainer(X_train, y_train, X_test=X_test, y_test=y_test, device='cpu')
    ct.train()
    # ct.backtest(df.iloc[-X_test.shape[0]:].copy(), fund_mean, fund_std, prob_threshold=0.1)
    ct.save()