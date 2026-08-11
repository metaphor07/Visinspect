import torch
from torch.utils.data import DataLoader, Dataset

from visinspect.models.patchcore import PatchCoreConfig, PatchCoreModel
from visinspect.models.student_teacher import StudentTeacherConfig, StudentTeacherModel


class TinyNormal(Dataset):
    def __len__(self):
        return 4
    def __getitem__(self, idx):
        return {"image": torch.randn(3, 64, 64)}


def test_patchcore_smoke():
    loader = DataLoader(TinyNormal(), batch_size=2)
    model = PatchCoreModel(PatchCoreConfig(pretrained=False, max_memory=32, coreset_ratio=0.2, projection_dim=16), torch.device("cpu"))
    model.fit(loader)
    scores, maps = model.predict_batch(torch.randn(2, 3, 64, 64), (64, 64))
    assert scores.shape == (2,)
    assert maps.shape == (2, 64, 64)


def test_student_teacher_smoke():
    loader = DataLoader(TinyNormal(), batch_size=2)
    model = StudentTeacherModel(StudentTeacherConfig(epochs=1, pretrained=False), torch.device("cpu"))
    hist = model.fit(loader)
    scores, maps = model.predict_batch(torch.randn(2, 3, 64, 64), (64, 64))
    assert len(hist) == 1
    assert scores.shape == (2,)
    assert maps.shape == (2, 64, 64)
