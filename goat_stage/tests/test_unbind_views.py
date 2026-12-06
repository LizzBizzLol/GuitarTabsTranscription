import unittest
import torch
from goat_stage.training.view_backend import UnbindViews


class ViewTests(unittest.TestCase):
    def test_shared_views_preserve_values_and_gradients(self):
        torch.manual_seed(42)
        first=torch.randn(2,3,7,4,requires_grad=True)
        second=first.detach().clone().requires_grad_(True)
        def calculation(x):
            state=torch.zeros(2,3,4)
            outputs=[]
            for i in range(7):
                state=x[:,:,i].tanh()*state+x[:,:,i]
                outputs.append(state.square().sum())
            return torch.stack(outputs).sum()
        left=calculation(first); left.backward()
        with UnbindViews() as mode: right=calculation(second)
        right.backward()
        self.assertEqual(mode.hits,14)
        self.assertEqual(len(mode.cache),1)
        self.assertTrue(torch.equal(left,right))
        self.assertTrue(torch.equal(first.grad,second.grad))

    def test_negative_index_and_non_basic_indexing(self):
        x=torch.arange(24).reshape(2,3,4)
        with UnbindViews():
            self.assertTrue(torch.equal(x[:,:,-1],torch.tensor([[3,7,11],[15,19,23]])))
            self.assertEqual(x[:,1:2,:].shape,(2,1,4))
            self.assertEqual(x[torch.tensor([True,False])].shape,(1,3,4))


if __name__=='__main__': unittest.main()
