"""IMDB sentiment classification and character-level language modeling."""
import json
import math
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import ART, fetch, imdb
from .models import SentimentLSTM, CharLSTM
from .generation import generate


def encode_reviews(reviews, length=96, vocab_size=20000):
    tokens=torch.zeros(len(reviews),length,dtype=torch.long)
    lengths=torch.empty(len(reviews),dtype=torch.long)
    for i,review in enumerate(reviews):
        words=[1]+[int(w)+3 if int(w)+3<vocab_size else 2 for w in review[-(length-1):]]
        tokens[i,:len(words)]=torch.tensor(words)
        lengths[i]=len(words)
    return tokens,lengths

@torch.no_grad()
def sentiment_eval(model,x,lengths,y):
    model.eval()
    logits=torch.cat([model(x[i:i+256],lengths[i:i+256]) for i in range(0,len(x),256)])
    pred=(logits>=0).long()
    return {"loss":float(nn.functional.binary_cross_entropy_with_logits(logits,y.float())),
            "accuracy":float((pred==y).float().mean()),
            "confusion_matrix":confusion_matrix(y,pred).tolist()}

def train_sentiment():
    torch.manual_seed(42); torch.set_num_threads(min(6,torch.get_num_threads()))
    ART.mkdir(exist_ok=True)
    reviews,labels,test_reviews,test_labels=imdb()
    x,lengths=encode_reviews(reviews)
    xt,lt=encode_reviews(test_reviews)
    y,yt=torch.tensor(labels,dtype=torch.long),torch.tensor(test_labels,dtype=torch.long)
    train,val=train_test_split(range(len(y)),test_size=2500,stratify=labels,random_state=42)
    model=SentimentLSTM()
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    rng=torch.Generator().manual_seed(42)
    history,best,best_state=[],-1,None
    for epoch in range(5):
        model.train()
        total,correct=0.,0
        order=torch.tensor(train)[torch.randperm(len(train),generator=rng)]
        for idx in order.split(128):
            opt.zero_grad(set_to_none=True)
            logits=model(x[idx],lengths[idx])
            loss=nn.functional.binary_cross_entropy_with_logits(logits,y[idx].float())
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=float(loss.detach())*len(idx)
            correct+=int(((logits.detach()>=0)==y[idx]).sum())
        validation=sentiment_eval(model,x[val],lengths[val],y[val])
        row={"epoch":epoch+1,"train_loss":total/len(train),"train_accuracy":correct/len(train),
             "val_loss":validation["loss"],"val_accuracy":validation["accuracy"]}
        history.append(row); print("IMDB",row,flush=True)
        if validation["accuracy"]>best:
            best=validation["accuracy"]
            best_state={k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    result={"history":history,"best_val_accuracy":best,"test":sentiment_eval(model,xt,lt,yt),
            "max_tokens":96,"vocab_size":20000}
    torch.save(model.state_dict(),ART/"sentiment-lstm.pt")
    (ART/"sentiment-results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print("IMDB test",result["test"],flush=True)

def train_char():
    torch.manual_seed(42); torch.set_num_threads(min(6,torch.get_num_threads()))
    ART.mkdir(exist_ok=True)
    text=fetch("shakespeare.txt").read_text(encoding="utf8")
    vocab=sorted(set(text)); lookup={c:i for i,c in enumerate(vocab)}
    encoded=torch.tensor([lookup[c] for c in text],dtype=torch.long)
    boundary=int(len(encoded)*.9)
    train,val=encoded[:boundary],encoded[boundary:]
    rng=torch.Generator().manual_seed(42)
    def batch(data, generator, n=32, length=80):
        starts=torch.randint(len(data)-length-1,(n,),generator=generator)
        idx=starts[:,None]+torch.arange(length)[None,:]
        return data[idx],data[idx+1]
    vrng=torch.Generator().manual_seed(123)
    validation=[batch(val,vrng) for _ in range(10)]
    model=CharLSTM(len(vocab))
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    history,best,best_state=[] ,math.inf,None
    for step in range(1,12001):
        if step in (3001,5001,10001):
            for group in opt.param_groups:
                group["lr"] = {3001:.001,5001:.0005,10001:.0003}[step]
        model.train()
        x,y=batch(train,rng)
        opt.zero_grad(set_to_none=True)
        logits,_=model(x)
        loss=nn.functional.cross_entropy(logits.reshape(-1,len(vocab)),y.reshape(-1))
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if step%100==0:
            model.eval()
            with torch.no_grad():
                losses=[]
                for a,b in validation:
                    out,_=model(a)
                    losses.append(float(nn.functional.cross_entropy(out.reshape(-1,len(vocab)),b.reshape(-1))))
            vloss=sum(losses)/len(losses)
            row={"step":step,"train_loss":float(loss.detach()),"val_loss":vloss,
                 "val_perplexity":math.exp(vloss)}
            history.append(row); print("Character LSTM",row,flush=True)
            if vloss<best:
                best=vloss
                best_state={k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    torch.save({"model":best_state,"vocab":vocab},ART/"char-lstm.pt")
    samples={str(t):generate(model,vocab,"To be",200,t,42) for t in (.5,.8,1.2)}
    result={"history":history,"best_val_loss":best,"samples":samples,
            "training_characters":len(train),"validation_characters":len(val)}
    (ART/"character-results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    fig,ax=plt.subplots(figsize=(7,4))
    for key in ("train_loss","val_loss"):
        ax.plot([r["step"] for r in history],[r[key] for r in history],label=key)
    ax.set(xlabel="Training step",ylabel="Cross-entropy",title="Character LSTM")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(ART/"character-loss.png",dpi=140); plt.close(fig)
