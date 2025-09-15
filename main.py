from src.networks.rltm import RLTM


def main():
    model = RLTM()
    model.fit()
    
if __name__ == '__main__':
    main()
