"""Record reproducible examples from the saved Fashion-MNIST classifier."""
import json
import torch
from .data import ART, FASHION_LABELS
from .models import FashionCNN
from .vision import setup, split_fashion, classify, gallery


def main():
    setup()
    _,_,test=split_fashion()
    model=FashionCNN()
    model.load_state_dict(torch.load(ART/"cnn.pt",map_location="cpu",weights_only=True))
    _,pred=classify(model,test)
    wrong=torch.nonzero(pred!=test[1]).flatten()[:10]
    gallery(test[0][:10],test[1][:10],pred[:10],"prediction-gallery.png","First ten test images")
    gallery(test[0][wrong],test[1][wrong],pred[wrong],"classification-errors.png","First ten CNN test errors")
    examples=[{"test_index":int(i),"actual":FASHION_LABELS[int(test[1][i])],
               "predicted":FASHION_LABELS[int(pred[i])]} for i in wrong]
    (ART/"error-examples.json").write_text(json.dumps(examples,indent=2),encoding="utf8")
    print(examples)

if __name__=="__main__":
    main()
