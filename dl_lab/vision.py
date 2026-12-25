"""Train Fashion-MNIST classifiers, denoising autoencoder and a digit GAN."""
import json
import numpy as np
import torch
from torch import nn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import ART, fashion, digits, FASHION_LABELS
from .models import FashionCNN, FashionMLP, DenoisingAE, Generator, Discriminator


def tensor_images(x):
    return torch.from_numpy(x.copy()).float().unsqueeze(1)/255

def setup():
    torch.manual_seed(42)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    ART.mkdir(exist_ok=True)

def split_fashion():
    x,y,xt,yt=fashion()
    train,val=train_test_split(np.arange(len(y)),test_size=5000,stratify=y,random_state=42)
    x,xt=tensor_images(x),tensor_images(xt)
    y,yt=torch.from_numpy(y.astype("int64")),torch.from_numpy(yt.astype("int64"))
    return (x[train],y[train]),(x[val],y[val]),(xt,yt)

def batches(x,y,shuffle=False,batch=256,generator=None):
    order=torch.randperm(len(x),generator=generator) if shuffle else torch.arange(len(x))
    for idx in order.split(batch): yield x[idx],y[idx]

@torch.no_grad()
def classify(model,pair):
    model.eval()
    x,y=pair
    logits=torch.cat([model(a) for a in x.split(512)])
    pred=logits.argmax(1)
    return {"accuracy":float((pred==y).float().mean()),
            "loss":float(nn.functional.cross_entropy(logits,y))},pred

def fit_classifier(model,train,val,epochs=12):
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    rng=torch.Generator().manual_seed(42)
    history,best,best_state=[],-1,None
    for epoch in range(epochs):
        model.train()
        total,correct=0.,0
        for x,y in batches(*train,shuffle=True,generator=rng):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=nn.functional.cross_entropy(logits,y)
            loss.backward(); optimizer.step()
            total+=float(loss.detach())*len(x)
            correct+=int((logits.detach().argmax(1)==y).sum())
        validation,_=classify(model,val)
        row={"epoch":epoch+1,"train_loss":total/len(train[0]),"train_accuracy":correct/len(train[0]),
             "val_loss":validation["loss"],"val_accuracy":validation["accuracy"]}
        history.append(row)
        if validation["accuracy"]>best:
            best=validation["accuracy"]
            best_state={k:v.clone() for k,v in model.state_dict().items()}
        print(type(model).__name__,row,flush=True)
    model.load_state_dict(best_state)
    return history

def gallery(images,labels,pred,name,title):
    fig,axes=plt.subplots(2,5,figsize=(11,6))
    for ax,i in zip(axes.flat,range(len(images))):
        ax.imshow(images[i].squeeze(),cmap="gray",vmin=0,vmax=1)
        ax.set_title(f"{FASHION_LABELS[int(labels[i])]}\nPred: {FASHION_LABELS[int(pred[i])]}",fontsize=8)
        ax.axis("off")
    fig.suptitle(title,y=.98)
    fig.subplots_adjust(top=.82,bottom=.05,hspace=.55,wspace=.15)
    fig.savefig(ART/name,dpi=140); plt.close(fig)

def train_classifiers():
    setup()
    train,val,test=split_fashion()
    results={}
    for name,cls in (("mlp",FashionMLP),("cnn",FashionCNN)):
        torch.manual_seed(42)
        model=cls()
        history=fit_classifier(model,train,val)
        metrics,pred=classify(model,test)
        metrics["confusion_matrix"]=confusion_matrix(test[1],pred).tolist()
        results[name]={"history":history,"test":metrics}
        torch.save(model.state_dict(),ART/(name+".pt"))
    x,y=test
    gallery(x[:10],y[:10],pred[:10],"prediction-gallery.png","First ten test images")
    wrong=torch.nonzero(pred!=y).flatten()[:10]
    gallery(x[wrong],y[wrong],pred[wrong],"classification-errors.png","First ten CNN test errors")
    (ART/"classification-results.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,result in results.items():
        h=result["history"]
        for ax,metric in zip(axes,("loss","accuracy")):
            for split,style in (("train","-"),("val","--")):
                ax.plot([r["epoch"] for r in h],[r[split+"_"+metric] for r in h],style,label=name+" "+split)
    for ax,metric in zip(axes,("loss","accuracy")):
        ax.set(xlabel="Epoch",ylabel=metric); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(ART/"classification-curves.png",dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(results["cnn"]["test"]["confusion_matrix"],cmap="Blues")
    ax.set(xlabel="Predicted",ylabel="Actual",title="CNN test confusion matrix")
    fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(ART/"confusion.png",dpi=140); plt.close(fig)
    print("Classifier test results", {n:r["test"]["accuracy"] for n,r in results.items()},flush=True)

def train_ae():
    setup()
    train,_,test=split_fashion()
    model=DenoisingAE()
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=torch.Generator().manual_seed(42)
    history=[]
    for epoch in range(12):
        model.train(); total=0.
        for clean,_ in batches(*train,shuffle=True,generator=rng):
            noisy=(clean+.4*torch.randn(clean.shape,generator=rng)).clamp(0,1)
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(model(noisy),clean)
            loss.backward(); opt.step(); total+=float(loss.detach())*len(clean)
        history.append(total/len(train[0]))
        print("Denoising AE",epoch+1,history[-1],flush=True)
    model.eval()
    clean=test[0]
    noisy=(clean+.4*torch.randn(clean.shape,generator=rng)).clamp(0,1)
    with torch.no_grad():
        restored=torch.cat([model(x) for x in noisy.split(512)])
    result={"train_mse":history,"noise_std":.4,"test_noisy_mse":float(nn.functional.mse_loss(noisy,clean)),
            "test_reconstruction_mse":float(nn.functional.mse_loss(restored,clean))}
    torch.save(model.state_dict(),ART/"denoising-ae.pt")
    (ART/"denoising-results.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    fig,axes=plt.subplots(3,8,figsize=(11,4.5))
    for row,images in zip(axes,(clean,noisy,restored)):
        for ax,image in zip(row,images[:8]):
            ax.imshow(image.squeeze(),cmap="gray",vmin=0,vmax=1); ax.axis("off")
    fig.suptitle("Clean / noisy / reconstructed"); fig.tight_layout()
    fig.savefig(ART/"denoising-gallery.png",dpi=140); plt.close(fig)

def train_gan():
    setup()
    x,y,xt,yt=digits()
    images=tensor_images(x).flatten(1)*2-1
    gen,disc=Generator(),Discriminator()
    gopt=torch.optim.Adam(gen.parameters(),lr=.0002,betas=(.5,.999))
    dopt=torch.optim.Adam(disc.parameters(),lr=.0002,betas=(.5,.999))
    criterion=nn.BCEWithLogitsLoss()
    rng=torch.Generator().manual_seed(42)
    fixed=torch.randn(25,100,generator=rng)
    history=[]
    for epoch in range(15):
        dtotal,gtotal,count=0.,0.,0
        for real in images[torch.randperm(len(images),generator=rng)].split(256):
            n=len(real)
            dopt.zero_grad(set_to_none=True)
            fake=gen(torch.randn(n,100,generator=rng))
            dloss=(criterion(disc(real),torch.ones(n,1)) +
                   criterion(disc(fake.detach()),torch.zeros(n,1)))/2
            dloss.backward(); dopt.step()
            gopt.zero_grad(set_to_none=True)
            for p in disc.parameters(): p.requires_grad=False
            gloss=criterion(disc(fake),torch.ones(n,1))
            gloss.backward(); gopt.step()
            for p in disc.parameters(): p.requires_grad=True
            dtotal+=float(dloss.detach())*n; gtotal+=float(gloss.detach())*n; count+=n
        history.append({"epoch":epoch+1,"discriminator_loss":dtotal/count,"generator_loss":gtotal/count})
        print("GAN",history[-1],flush=True)
    with torch.no_grad(): samples=(gen(fixed).reshape(5,5,28,28)+1)/2
    fig,axes=plt.subplots(5,5,figsize=(6,6))
    for ax,image in zip(axes.flat,samples.reshape(-1,28,28)):
        ax.imshow(image,cmap="gray",vmin=0,vmax=1); ax.axis("off")
    fig.suptitle("Generated MNIST samples"); fig.tight_layout()
    fig.savefig(ART/"gan-samples.png",dpi=140); plt.close(fig)
    torch.save(gen.state_dict(),ART/"gan-generator.pt")
    (ART/"gan-results.json").write_text(json.dumps(history,indent=2),encoding="utf8")
