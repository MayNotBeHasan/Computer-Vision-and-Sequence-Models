"""Run one experiment or all experiments from the project root."""
import argparse
from .vision import train_classifiers, train_ae, train_gan
from .sequence import train_sentiment, train_char

EXPERIMENTS={"fashion":train_classifiers,"denoising":train_ae,"gan":train_gan,
             "sentiment":train_sentiment,"character":train_char}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--part",choices=["all",*EXPERIMENTS],default="all")
    args=parser.parse_args()
    for name,run in EXPERIMENTS.items():
        if args.part in ("all",name):
            print("Starting",name,flush=True)
            run()
