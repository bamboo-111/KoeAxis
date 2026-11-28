"""Purge expired job audio. Requires exclusive control of the job tree.

POSIX directory descriptors and O_NOFOLLOW prevent symlink traversal. They cannot
prevent a process with write access from renaming an already-open directory out
of the tree: run only while all writers to the tree and its ancestors are stopped.
Unsupported platforms fail closed. The root contains immediate job directories.
"""
import argparse
import datetime as dt
import json
import math
import os
import stat
import sys
import uuid

EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".mp4", ".mkv", ".webm"}
DIR_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)


def supported():
    return (
        os.name == "posix"
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and os.unlink in os.supports_dir_fd
        and os.scandir in os.supports_fd
    )


def open_root(path):
    absolute = os.path.abspath(path)
    fd = os.open(os.path.sep, DIR_FLAGS)
    try:
        for part in absolute.split(os.path.sep):
            if part:
                new = os.open(part, DIR_FLAGS, dir_fd=fd)
                os.close(fd)
                fd = new
        return fd, absolute
    except BaseException:
        os.close(fd)
        raise


def expired(job_fd, now, ttl):
    try:
        fd = os.open("progress.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=job_fd)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return False
            data = json.loads(stream.read(1024 * 1024 + 1))
        if data.get("stage") != "fixed-chain" or data.get("status") not in ("completed", "failed"):
            return False
        stamp = dt.datetime.fromisoformat(data["updated_at"].replace("Z", "+00:00"))
        return stamp.utcoffset() is not None and (now - stamp).total_seconds() > ttl * 3600
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return False


def collect(fd, prefix, result, errors):
    try:
        with os.scandir(fd) as entries:
            names = sorted(entry.name for entry in entries)
    except OSError as exc:
        errors.append(str(exc))
        return
    for name in names:
        try:
            info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            path = prefix + (name,)
            if stat.S_ISDIR(info.st_mode):
                child = os.open(name, DIR_FLAGS, dir_fd=fd)
                try:
                    if os.fstat(child).st_ino != info.st_ino or os.fstat(child).st_dev != info.st_dev:
                        raise OSError("directory changed during scan")
                    collect(child, path, result, errors)
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode) and os.path.splitext(name)[1].lower() in EXTENSIONS:
                result.append((path, info.st_dev, info.st_ino, info.st_size))
        except OSError as exc:
            errors.append(str(exc))


def purge(root, ttl, dry_run=False, now=None, exclusive_tree=False):
    if not supported():
        raise RuntimeError("secure descriptor-relative operations unavailable on this platform")
    if not dry_run and not exclusive_tree:
        raise RuntimeError("destructive purge requires --exclusive-tree; stop all writers first")
    root_fd, absolute = open_root(root)
    errors, candidates = [], []
    deleted = size = 0
    try:
        with os.scandir(root_fd) as entries:
            jobs = sorted(entry.name for entry in entries)
        for name in jobs:
            try:
                job = os.open(name, DIR_FLAGS, dir_fd=root_fd)
            except OSError:
                continue
            try:
                if expired(job, now or dt.datetime.now(dt.timezone.utc), ttl):
                    collect(job, (name,), candidates, errors)
            finally:
                os.close(job)
        if candidates:
            manifest_name = "purge-audio-" + uuid.uuid4().hex + ".jsonl"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            manifest_fd = os.open(manifest_name, flags, 0o600, dir_fd=root_fd)
            with os.fdopen(manifest_fd, "w", encoding="utf-8", newline="\n") as manifest:
                for parts, _, _, length in candidates:
                    manifest.write(
                        json.dumps({"path": os.path.join(absolute, *parts), "size": length}, ensure_ascii=True)
                        + "\n"
                    )
                manifest.flush()
                os.fsync(manifest.fileno())
            os.fsync(root_fd)
        if not dry_run:
            for parts, dev, ino, length in candidates:
                parent = os.dup(root_fd)
                try:
                    for part in parts[:-1]:
                        new = os.open(part, DIR_FLAGS, dir_fd=parent)
                        os.close(parent)
                        parent = new
                    info = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino, info.st_size) != (dev, ino, length):
                        raise OSError("file changed since manifest")
                    os.unlink(parts[-1], dir_fd=parent)
                    deleted += 1
                    size += length
                except OSError as exc:
                    errors.append(str(exc))
                finally:
                    os.close(parent)
        return deleted, size, errors
    finally:
        os.close(root_fd)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="directory containing job directories")
    parser.add_argument("--ttl-hours", default=os.environ.get("KOEAXIS_AUDIO_TTL_HOURS"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--exclusive-tree",
        action="store_true",
        help="assert all writers to the tree and its ancestors are stopped",
    )
    args = parser.parse_args(argv)
    if args.ttl_hours is None:
        print("deleted_files=0 deleted_bytes=0 (TTL unset)")
        return 0
    try:
        ttl = float(args.ttl_hours)
        if not math.isfinite(ttl) or ttl < 0:
            raise ValueError("TTL must be finite and nonnegative")
        count, size, errors = purge(args.root, ttl, args.dry_run, exclusive_tree=args.exclusive_tree)
    except (ValueError, OSError, RuntimeError) as exc:
        print("purge failed: " + str(exc), file=sys.stderr)
        return 1
    print(f"deleted_files={count} deleted_bytes={size}")
    for error in errors:
        print("purge error: " + error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
