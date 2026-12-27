import os, sys, types, pathlib
from training import storage

def test_checkpoint_layout(tmp_path, monkeypatch):
    logs=tmp_path/"data/logs"; models=tmp_path/"data/models"
    monkeypatch.setattr(storage,"LOGS",logs); monkeypatch.setattr(storage,"MODELS",models)
    fake=types.SimpleNamespace(save=lambda obj,path: pathlib.Path(path).write_bytes(obj))
    monkeypatch.setitem(sys.modules,"torch",fake)
    run=logs/"Chinese-LiPS/experiment"; run.mkdir(parents=True)
    p=run/"final.pt"; physical=models/"Chinese-LiPS/experiment/final.pt"
    storage.save_checkpoint(b"first",p)
    assert p.is_symlink() and p.resolve()==physical.resolve() and physical.read_bytes()==b"first"
    storage.save_checkpoint(b"second",p)
    assert p.is_symlink() and p.read_bytes()==b"second"
    assert list(physical.parent.iterdir())==[physical]
    # Retain compatibility for a previous run that hasn't been migrated yet.
    legacy=tmp_path/"old/final.pt"; storage.save_checkpoint(b"old",legacy)
    assert legacy.is_file() and not legacy.is_symlink()
