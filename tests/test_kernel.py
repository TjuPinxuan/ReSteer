import torch
from cobras.utils.kernels import NormedPolyClassifier, RFFClassifier

def test_conditional_gradient():
    torch.manual_seed(42)
    h, a = torch.randn(12, 4), torch.randn(12, 4)
    def features(h,a): return torch.cat((h,a,a-h),dim=-1)
    clf=NormedPolyClassifier(n_components=64,degree=2,gamma=0.1,coef0=1.0)
    clf.fit(features(h,a+1),features(h,a-1))
    feedback=a[:3].clone().requires_grad_(True)
    z=features(h[:3],feedback)
    score=(clf.kernel(z)@clf.coef).sum()
    expected=torch.autograd.grad(score,feedback)[0]
    _,g2,g3=clf.grad(z.detach()).chunk(3,dim=-1)
    torch.testing.assert_close(g2+g3,expected*clf.dre_coeff,atol=1e-5,rtol=1e-4)


def test_density_ratio_corrects_class_prior_for_identical_classes():
    x = torch.zeros(1, 4)
    clf = RFFClassifier(n_components=32).fit(x.repeat(4, 1), x)
    torch.testing.assert_close(clf.density_ratio(x), torch.ones(1), atol=1e-3, rtol=0)
    torch.testing.assert_close(clf.density_ratio(x).log(), clf.log_dre(x))
