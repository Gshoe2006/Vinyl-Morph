"""ROCm kernel pruning keeps exactly this machine's GPU families. Pure Python."""
import os

import rocm_prune
from rocm_prune import family_name, is_needed, machine_families, prune

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_family_names_from_kfd_target_versions():
    assert family_name(110001) == "gfx1101"   # RX 7800 XT
    assert family_name(100306) == "gfx1036"   # Radeon 610M
    assert family_name(90010) == "gfx90a"     # stepping is hex
    assert family_name(90402) == "gfx942"
    assert family_name(120001) == "gfx1201"


def test_machine_families_reads_gpu_nodes_and_skips_cpus(tmp_path):
    for i, version in enumerate((0, 110001, 100306)):
        node = tmp_path / str(i)
        node.mkdir()
        (node / "properties").write_text(f"cpu_cores_count 8\ngfx_target_version {version}\n")
    (tmp_path / "3").mkdir()
    (tmp_path / "3" / "properties").write_text("garbage\n")
    assert machine_families(str(tmp_path / "*" / "properties")) == {"gfx1101", "gfx1036"}
    assert machine_families(str(tmp_path / "missing" / "*")) == set()


KEEP = {"gfx1101", "gfx1036"}


def test_keeps_our_families_shared_files_and_covering_generic_targets():
    assert is_needed("TensileLibrary_HH_HH_HA_Bias_gfx1101.co", KEEP)
    assert is_needed("libhipblaslt.so", KEEP)
    assert is_needed("gfx1036_30.kdb", KEEP)
    assert is_needed("kernels_gfx11-generic.kpack", KEEP)
    assert is_needed("TensileLibrary_lazy_gfx1100_gfx1101.dat", KEEP)


def test_drops_other_families():
    for name in ("TensileLibrary_HH_HH_HA_Bias_gfx1100.co", "gfx942_304.kdb",
                 "Kernels.so-000-gfx90a.hsaco", "kernels_gfx12-generic.kpack",
                 "TensileLibrary_lazy_gfx1030.dat", "gfx1010.kpack"):
        assert not is_needed(name, KEEP), name


def test_prune_only_touches_rocm_folders(tmp_path):
    lib = tmp_path / "_rocm_sdk_libraries" / "lib" / "rocblas"
    lib.mkdir(parents=True)
    for name in ("a_gfx1101.co", "a_gfx1100.co", "librocblas.so"):
        (lib / name).write_bytes(b"x" * 10)
    other = tmp_path / "torch"
    other.mkdir()
    (other / "kernels_gfx1100.bin").write_bytes(b"x")

    assert prune(str(tmp_path), KEEP, dry_run=True) == (1, 10)
    assert (lib / "a_gfx1100.co").exists()
    assert prune(str(tmp_path), KEEP) == (1, 10)
    assert sorted(os.listdir(lib)) == ["a_gfx1101.co", "librocblas.so"]
    assert (other / "kernels_gfx1100.bin").exists()
    assert prune(str(tmp_path), set()) == (0, 0)  # no AMD GPU: nothing removed


def test_launchers_prune_rocm_and_restamp_on_new_gpus():
    with open(os.path.join(ROOT, "packaging", "common", "vinyl-morph"), encoding="utf-8") as f:
        launcher = f.read()
    assert 'rocm_prune.py" "$(site_dir)"' in launcher
    assert "gpus=$(gpu_families)" in launcher  # a new GPU family triggers a reinstall
    assert "VINYL_MORPH_KEEP_ALL_GPUS" in launcher
    with open(os.path.join(ROOT, "install.sh"), encoding="utf-8") as f:
        assert "rocm_prune.py" in f.read()
    for script in ("packaging/build-packages.sh", "packaging/appimage/build-appimage.sh",
                   "packaging/flatpak/io.github.gshoe2006.VinylMorph.yml"):
        with open(os.path.join(ROOT, script), encoding="utf-8") as f:
            assert "rocm_prune.py" in f.read(), script


def test_cli_without_amd_gpu_removes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rocm_prune, "KFD_NODES", str(tmp_path / "none" / "*"))
    monkeypatch.setattr(rocm_prune, "machine_families",
                        lambda pattern=None: set())
    assert rocm_prune.main([str(tmp_path)]) == 0
    assert "nothing removed" in capsys.readouterr().out
    assert rocm_prune.main([]) == 2
