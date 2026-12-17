from solar_v2_data import ART,prepare
from solar_v2_net import train_classifier
import argparse

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=8);p.add_argument('--samples',type=int,default=6000);p.add_argument('--batch',type=int,default=24)
    p.add_argument('--mod',choices=['all','EO','IR'],default='all');p.add_argument('--fold',type=int,default=-1)
    a=p.parse_args();index=prepare()
    for fold in (range(3) if a.fold<0 else [a.fold]):
        for mod in (['EO','IR'] if a.mod=='all' else [a.mod]):
            train_classifier(index,mod,fold,a.epochs,a.samples,a.batch)
