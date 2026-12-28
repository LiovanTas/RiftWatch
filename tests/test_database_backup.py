from types import SimpleNamespace
import pytest
from tools import database_backup as db


def fake(args, **options):
    if args[0]=="psql":
        return SimpleNamespace(stdout=b"1024")
    if args[0]=="pg_dump":
        options["stdout"].write(b"PGDMPexample")
    else:
        assert args[0]=="pg_restore" and "-d" not in args
        assert options["stdin"].read()==b"PGDMPexample"
        return SimpleNamespace(stdout=b"10; 0 42 TABLE DATA public matches rw\n"
                                     b"11; 0 43 TABLE DATA public match_timelines rw\n")


def test_create_and_verify(tmp_path,monkeypatch):
    monkeypatch.setattr(db,"command",fake)
    monkeypatch.setattr(db.shutil,"disk_usage",lambda _:SimpleNamespace(free=db.RESERVE+2048))
    archive=db.backup(tmp_path)
    db.verify(archive)
    assert list(tmp_path.iterdir())==[archive]


def test_low_space_stops_before_dump(tmp_path,monkeypatch):
    monkeypatch.setattr(db,"command",fake)
    monkeypatch.setattr(db.shutil,"disk_usage",lambda _:SimpleNamespace(free=db.RESERVE))
    with pytest.raises(RuntimeError,match="space"):
        db.backup(tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure",["toc","stream"])
def test_bad_archive_never_published(tmp_path,monkeypatch,failure):
    def failed(args, **kwargs):
        if args[0]=="pg_restore":
            if failure=="toc":
                return SimpleNamespace(stdout=b"10; 0 42 TABLE DATA public matches rw")
            if "--list" not in args:
                raise RuntimeError("truncated")
        return fake(args,**kwargs)
    monkeypatch.setattr(db,"command",failed)
    monkeypatch.setattr(db.shutil,"disk_usage",lambda _:SimpleNamespace(free=db.RESERVE+2048))
    previous=tmp_path/"old.dump"
    previous.write_bytes(b"saved")
    with pytest.raises(RuntimeError):
        db.backup(tmp_path)
    assert list(tmp_path.iterdir())==[previous] and previous.read_bytes()==b"saved"


@pytest.mark.parametrize("missing",[False,True])
def test_restore_drill_isolated_and_removed_on_failure(tmp_path,missing):
    archive=tmp_path/"sample.dump"
    archive.write_bytes(b"fixture")
    calls=[]
    def run(args,**kwargs):
        calls.append(args)
        if "pg_restore" in args:
            assert kwargs["stdin"].read()==b"fixture"
            assert args[args.index("-d")+1]=="drill" and "--exit-on-error" in args
        return SimpleNamespace(stdout=(b"40|39|38" if missing else b"40|40|38")
                               if "psql" in args else b"postgres")
    if missing:
        with pytest.raises(ValueError,match="orphan"):
            db.drill(archive,run)
    else:
        assert db.drill(archive,run)=={"timelines":40,"ranked":38}
    launch=calls[0]
    name=launch[launch.index("--name")+1]
    assert name.startswith("riftwatch-drill-")
    assert "--network=none" in launch and "--pull=never" in launch
    assert all(args[:4]==["docker","exec","-i",name] for args in calls[1:-1])
    assert calls[-1]==["docker","rm","-f","-v",name]
    assert archive.read_bytes()==b"fixture"
