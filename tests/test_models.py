import unittest
import torch
from dl_lab.models import FashionCNN, FashionMLP, DenoisingAE, SentimentLSTM, CharLSTM, Generator, Discriminator
from dl_lab.generation import generate


class ModelTests(unittest.TestCase):
    def test_vision_shapes(self):
        torch.set_num_threads(2)
        x=torch.rand(2,1,28,28)
        self.assertEqual(tuple(FashionCNN()(x).shape),(2,10))
        self.assertEqual(tuple(FashionMLP()(x).shape),(2,10))
        self.assertEqual(tuple(DenoisingAE()(x).shape),(2,1,28,28))

    def test_sequence_and_gan_shapes(self):
        model=SentimentLSTM()
        self.assertEqual(tuple(model(torch.ones(2,5,dtype=torch.long),torch.tensor([5,3])).shape),(2,))
        generated=Generator()(torch.randn(2,100))
        self.assertEqual(tuple(generated.shape),(2,784))
        self.assertEqual(tuple(Discriminator()(generated).shape),(2,1))

    def test_generation(self):
        model=CharLSTM(3).eval()
        first=generate(model,list("abc"),"ab",8,.8,42)
        self.assertEqual(len(first),10)
        self.assertEqual(first,generate(model,list("abc"),"ab",8,.8,42))
        with self.assertRaises(ValueError):
            generate(model,list("abc"),"z",8,.8)


if __name__=="__main__":
    unittest.main()
