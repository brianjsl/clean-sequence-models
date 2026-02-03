import torch
import unittest
from sequence_models.models.rnn import RNN

class TestRNN(unittest.TestCase):
    def setUP(self):
        torch.manual_seed(0)
    
    def test_shape(self):
        rnn = RNN(10, 20, 15, 3)
        x = torch.randn((5, 30, 10))
        out = rnn(x)

        self.assertEqual((5, 30, 15), out.shape)


if __name__ == '__main__':
    unittest.main()