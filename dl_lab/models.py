"""Small, readable PyTorch models for the Week 3 experiments."""
import torch
from torch import nn


class FashionCNN(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Flatten(),nn.Linear(64*7*7,128),nn.ReLU(),nn.Linear(128,10))


class FashionMLP(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Flatten(),nn.Linear(784,256),nn.ReLU(),
                         nn.Linear(256,128),nn.ReLU(),nn.Linear(128,10))


class DenoisingAE(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Flatten(),nn.Linear(784,256),nn.ReLU(),nn.Linear(256,64),nn.ReLU(),
                         nn.Linear(64,256),nn.ReLU(),nn.Linear(256,784),nn.Sigmoid(),
                         nn.Unflatten(1,(1,28,28)))


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size=20000):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,48,padding_idx=0)
        self.lstm=nn.LSTM(48,64,batch_first=True)
        self.output=nn.Linear(64,1)

    def forward(self, tokens, lengths):
        sequence,_=self.lstm(self.embedding(tokens))
        final=sequence[torch.arange(len(tokens),device=tokens.device),lengths-1]
        return self.output(final).squeeze(1)


class CharLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,64)
        self.lstm=nn.LSTM(64,128,batch_first=True)
        self.output=nn.Linear(128,vocab_size)

    def forward(self, tokens, state=None):
        sequence,state=self.lstm(self.embedding(tokens),state)
        return self.output(sequence),state


class Generator(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(100,256),nn.LeakyReLU(.2),nn.Linear(256,512),
                         nn.LeakyReLU(.2),nn.Linear(512,784),nn.Tanh())


class Discriminator(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(784,512),nn.LeakyReLU(.2),nn.Linear(512,256),
                         nn.LeakyReLU(.2),nn.Linear(256,1))
