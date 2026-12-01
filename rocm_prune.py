"""Remove PyTorch ROCm kernel files for AMD GPU families this machine doesn't have.

PyTorch's ROCm wheels carry GPU kernels for every supported family (gfx908 to
gfx1250), about 11 GB of the 18 GB install. A machine only needs the files for
its own GPUs, so the installers drop the rest after installing PyTorch:

    python rocm_prune.py SITE_PACKAGES [--dry-run]

Files are kept for every family listed in /sys/class/kfd (and for generic
targets such as gfx11-generic that cover them). Nothing is removed when no AMD
GPU is listed there. Adding a GPU of another family later needs a reinstall;
the launcher notices that (the family list is part of its setup stamp).
Pure Python, no dependencies.
"""
import glob
import os
import re
import sys

KFD_NODES = "/sys/class/kfd/kfd/topology/nodes/*/properties"
# gfx1101, gfx90a, gfx942, and the generic gfx11 / gfx9-4 style targets.
_TOKEN = re.compile(r"gfx([0-9]{1,4}[a-f]?)")


def family_name(target_version):
    """KFD's gfx_target_version (110001) as a family name (gfx1101).

    The last two digits are the stepping, printed in hex (90010 -> gfx90a).
    """
    v = int(target_version)
    return "gfx%d%d%x" % (v // 10000, (v // 100) % 100, v % 100)


def machine_families(pattern=KFD_NODES):
    """The AMD GPU families the kernel driver lists, e.g. {"gfx1101", "gfx1036"}."""
    families = set()
    for props in glob.glob(pattern):
        try:
            with open(props, encoding="ascii", errors="replace") as f:
                for line in f:
                    if line.startswith("gfx_target_version"):
                        v = int(line.split()[1])
                        if v > 0:  # 0 is a CPU node
                            families.add(family_name(v))
        except (OSError, ValueError, IndexError):
            pass
    return families


def is_needed(filename, keep):
    """Whether a file serves one of the families in ``keep``.

    Files that name no family are shared and always kept. A file naming a
    generic target (gfx11) is kept when one of ours starts with it.
    """
    tokens = ["gfx" + t for t in _TOKEN.findall(filename)]
    if not tokens:
        return True
    return any(k == t or k.startswith(t) for t in tokens for k in keep)


def prune(site, keep, dry_run=False):
    """Remove unneeded files under ``site``'s ROCm folders. Returns (files, bytes)."""
    removed = freed = 0
    if not keep:
        return removed, freed
    for root in glob.glob(os.path.join(site, "_rocm_sdk_*")):
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if is_needed(name, keep):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    freed += os.lstat(path).st_size
                    if not dry_run:
                        os.remove(path)
                    removed += 1
                except OSError:
                    pass
    return removed, freed


def main(argv):
    args = [a for a in argv if a != "--dry-run"]
    if len(args) != 1:
        print(__doc__.strip().splitlines()[0])
        print("usage: rocm_prune.py SITE_PACKAGES [--dry-run]")
        return 2
    keep = machine_families()
    if not keep:
        print("rocm_prune: no AMD GPU listed in /sys/class/kfd; nothing removed")
        return 0
    removed, freed = prune(args[0], keep, dry_run="--dry-run" in argv)
    verb = "would remove" if "--dry-run" in argv else "removed"
    print(f"rocm_prune: keeping {', '.join(sorted(keep))}; {verb} {removed} files "
          f"({freed / 2**30:.1f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
