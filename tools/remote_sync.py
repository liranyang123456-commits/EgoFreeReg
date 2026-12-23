"""Cloud-Local SSH synchronization & remote execution utility for EgoFreeReg."""
import argparse
import io
import os
import posixpath
import sys
import tarfile
import time
from pathlib import Path
import paramiko

ROOT_DIR = Path(__file__).resolve().parents[1]

def load_env():
    env_file = ROOT_DIR / ".env"
    cfg = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip()
    return {
        "host": os.environ.get("REMOTE_HOST", cfg.get("REMOTE_HOST", "")),
        "port": int(os.environ.get("REMOTE_PORT", cfg.get("REMOTE_PORT", "22"))),
        "user": os.environ.get("REMOTE_USER", cfg.get("REMOTE_USER", "root")),
        "password": os.environ.get("REMOTE_PASS", cfg.get("REMOTE_PASS", "")),
        "remote_dir": os.environ.get("REMOTE_DIR", cfg.get("REMOTE_DIR", "/data/ego_free_view_reg")),
    }

def connect(cfg):
    # The SSH gateway intermittently drops the protocol banner; retry a few times.
    last_err = None
    for attempt in range(5):
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            client.connect(
                cfg["host"],
                port=cfg["port"],
                username=cfg["user"],
                password=cfg["password"],
                timeout=20,
                banner_timeout=30,
                auth_timeout=30,
            )
            return client
        except (paramiko.SSHException, EOFError, OSError) as err:
            if isinstance(err, paramiko.AuthenticationException) and "timeout" not in str(err).lower():
                raise
            last_err = err
            client.close()
            time.sleep(2.0 + 2.0 * attempt)
    raise RuntimeError(f"SSH connection failed after 5 attempts: {last_err}")

def run_remote(client, cmd, timeout=600):
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err

def push_code(client, cfg):
    exclude_dirs = {".git", "__pycache__", "data", "outputs", ".pytest_cache"}
    exclude_files = {".env"}
    buf = io.BytesIO()
    count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path in ROOT_DIR.rglob("*"):
            rel = path.relative_to(ROOT_DIR)
            if any(part in exclude_dirs for part in rel.parts):
                continue
            if path.name in exclude_files or path.suffix in {".pyc", ".tar", ".zip", ".pt", ".pth", ".mp4", ".pdf", ".png"}:
                continue
            if path.is_file():
                if path.suffix == ".sh":
                    raw = path.read_bytes().replace(b"\r\n", b"\n")
                    ti = tarfile.TarInfo(name=rel.as_posix())
                    ti.size = len(raw)
                    ti.mode = 0o755
                    tar.addfile(ti, io.BytesIO(raw))
                else:
                    tar.add(str(path), arcname=rel.as_posix())
                count += 1
    buf.seek(0)
    remote_dir = cfg["remote_dir"]
    run_remote(client, f"mkdir -p {remote_dir}")
    sftp = client.open_sftp()
    remote_tar = posixpath.join(remote_dir, "_sync_bundle.tar.gz")
    sftp.putfo(buf, remote_tar)
    sftp.close()
    rc, out, err = run_remote(client, f"cd {remote_dir} && tar -xzf _sync_bundle.tar.gz && rm -f _sync_bundle.tar.gz")
    if rc != 0:
        raise RuntimeError(f"Remote unpack failed: {err}")
    print(f"[SYNC PUSH] Synced {count} files -> {remote_dir}")

def pull_path(client, cfg, rel_path):
    remote_dir = cfg["remote_dir"]
    remote_target = posixpath.join(remote_dir, rel_path)
    remote_tar = posixpath.join(remote_dir, "_pull_bundle.tar.gz")
    rc, out, err = run_remote(
        client,
        f"cd {remote_dir} && tar -czf _pull_bundle.tar.gz {rel_path}",
        timeout=300,
    )
    if rc != 0:
        raise RuntimeError(f"Remote pack failed ({rc}): {err}")
    sftp = client.open_sftp()
    buf = io.BytesIO()
    sftp.getfo(remote_tar, buf)
    sftp.remove(remote_tar)
    sftp.close()
    buf.seek(0)
    with tarfile.open(fileobj=buf, mode="r:gz") as tar:
        tar.extractall(path=str(ROOT_DIR))
    print(f"[SYNC PULL] Pulled {rel_path} -> {ROOT_DIR / rel_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="Inspect remote GPU, envs, and 3D datasets")
    parser.add_argument("--push", action="store_true", help="Push local code workspace to remote")
    parser.add_argument("--pull", type=str, default=None, help="Pull relative folder/file from remote")
    parser.add_argument("--exec", dest="cmd", type=str, default=None, help="Execute bash command on remote")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    cfg = load_env()
    client = connect(cfg)
    try:
        if args.probe:
            probe_script = r"""
df -h /data
echo "=== CONDA ENVS ==="
ls -d /data/miniconda /data/envs/* /data/miniconda/envs/* 2>/dev/null
for py in /data/miniconda/bin/python /data/envs/*/bin/python /data/miniconda/envs/*/bin/python; do
  if [ -x "$py" ]; then
    echo "--- $py ---"
    $py -c "
import sys
mods = ['torch','torchvision','numpy','scipy','cv2','trimesh','open3d','PIL','matplotlib','gsplat','pytorch3d','nvdiffrast','timm','transformers']
ok = []
for m in mods:
    try:
        __import__(m)
        ok.append(m)
    except Exception:
        pass
import torch
print('Py:', sys.version.split()[0], 'Torch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'Mods:', ','.join(ok))
" 2>/dev/null
  fi
done
echo "=== SCANNET SAMPLE ==="
find /data/datasets/scannet -maxdepth 4 | head -n 35
echo "=== C3VD & STEREOMIS & IMED ==="
find /data/ego_motion_3DGaussian/data -maxdepth 3 | head -n 45
echo "=== 4D-CT ==="
find /data/m2_breath_reg/data -maxdepth 3 | head -n 30
"""
            rc, out, err = run_remote(client, probe_script, timeout=120)
            sys.stdout.buffer.write(out.encode("utf-8", errors="replace"))
            if err.strip():
                sys.stderr.buffer.write(err.encode("utf-8", errors="replace"))
        if args.push:
            push_code(client, cfg)
        if args.cmd:
            rc, out, err = run_remote(client, f"mkdir -p {cfg['remote_dir']} && cd {cfg['remote_dir']} && {args.cmd}", timeout=args.timeout)
            sys.stdout.buffer.write(out.encode("utf-8", errors="replace"))
            if err.strip():
                sys.stderr.buffer.write(err.encode("utf-8", errors="replace"))
            if rc != 0:
                sys.exit(rc)
        if args.pull:
            pull_path(client, cfg, args.pull)
    finally:
        client.close()

if __name__ == "__main__":
    main()
