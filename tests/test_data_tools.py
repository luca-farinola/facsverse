"""tools/package_data.py (zip for Zenodo) and tools/download_data.py (download from Zenodo), offline."""
import hashlib
import importlib.util
import io
import json
import zipfile

import pytest

from conftest import ROOT


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_anonymize_paths_keeps_folders_and_file_names():
    P = _tool("package_data")
    text = ('<DataSet uri="file:/Z:/lab/Luca/Proj/Data/FCS_Files/BM/A1%20x.fcs" sampleID="1" />'
            '<Table outputFile="file:/C:/Users/someone/Documents/Table" />'
            '<Workspace path="file:/Z:/lab/Luca/Proj/Data/FlowjoSession.wsp" />')
    out = P.anonymize_workspace(text)
    assert 'uri="file:./FCS_Files/BM/A1%20x.fcs"' in out
    assert "someone" not in out and "Luca" not in out and 'outputFile=""' in out
    assert '"file:./FlowjoSession.wsp"' in out


def test_package_data_zip(tmp_path, synthetic):
    import shutil

    P = _tool("package_data")
    data = tmp_path / "Data"
    shutil.copytree(synthetic.fcs_dir, data / "FCS_Files")
    shutil.copy(synthetic.wsp, data / "FlowjoSession.wsp")
    assert P.main(["--data", str(data), "--out", str(tmp_path / "dist"), "--anonymize-paths"]) == 0
    with zipfile.ZipFile(tmp_path / "dist" / P.ZIP_NAME) as z:
        names = z.namelist()
        assert "FlowjoSession.wsp" in names and sum(n.startswith("FCS_Files/") for n in names) == 12
        assert "file:/D:/Cytometry" not in z.read("FlowjoSession.wsp").decode()


def test_download_checks_md5_and_unpacks(tmp_path, monkeypatch):
    D = _tool("download_data")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("FlowjoSession.wsp", "<Workspace/>")
        z.writestr("FCS_Files/BM/A1.fcs", "x")
    payload = buf.getvalue()
    record = {"files": [{"key": "facsverse_example_data.zip", "size": len(payload),
                         "checksum": "md5:" + hashlib.md5(payload).hexdigest(),
                         "links": {"self": "https://zenodo.example/file"}}]}

    def fake_get(url):
        return io.BytesIO(json.dumps(record).encode() if "api/records" in url else payload)

    monkeypatch.setattr(D, "_get", fake_get)
    out = tmp_path / "Data"
    assert D.main(["--record", "123", "--out", str(out)]) == 0
    assert (out / "FlowjoSession.wsp").exists() and (out / "FCS_Files" / "BM" / "A1.fcs").exists()
    assert D.main(["--record", "123", "--out", str(out)]) == 0          # already there: kept
    record["files"][0]["checksum"] = "md5:" + "0" * 32
    with pytest.raises(ValueError, match="Checksum"):
        D.main(["--record", "123", "--out", str(out), "--force"])
    assert D.main(["--out", str(tmp_path / "x")]) == 1                   # no record number set
