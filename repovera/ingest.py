"""Repository ingestion and filesystem walking (Section III-B)."""

from __future__ import annotations

import io
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv

load_dotenv()

MAX_FILE_BYTES = 300 * 1024  # 300 KB demo guard
MAX_FILES = 3000             # 3000 files demo guard
CLONE_TIMEOUT_SEC = 120

IGNORE_DIRS = {
    ".git",
    ".svn",
    ".hg",
    ".bzr",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    "venv",
    ".venv",
    "env",
    ".env",
    "node_modules",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    "out",
    "coverage",
    ".eggs",
    ".idea",
    ".vscode",
}

BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico", ".webp", ".bmp", ".tiff",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".exe", ".dylib", ".class", ".o", ".a", ".lib", ".wasm",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar", ".whl", ".egg", ".jar", ".war",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".mp3", ".wav", ".ogg", ".flac", ".mp4", ".mov", ".avi", ".mkv", ".webm",
    ".sqlite", ".sqlite3", ".db", ".faiss", ".npy", ".npz", ".bin", ".pkl", ".pickle", ".pt", ".pth", ".onnx",
    ".lock", ".po", ".pot", ".mo",
}


class RepoIngestionError(RuntimeError):
    """Raised when a local path or remote repository cannot be ingested."""


@dataclass
class GitHubTarget:
    owner: str
    repo: str
    branch: Optional[str] = None
    subpath: Optional[str] = None
    clone_url: str = ""
    canonical_url: str = ""


@dataclass
class IngestResult:
    source: str
    root_dir: Path
    scan_dir: Path
    files: list[str]
    repo_name: str
    branch: str
    commit: str
    cache_key: str
    is_remote: bool
    warnings: list[str] = field(default_factory=list)
    total_seen_files: int = 0
    skipped_large: int = 0
    skipped_binary: int = 0
    temp_dir: Optional[Path] = None


def parse_github_url(target: str) -> Optional[GitHubTarget]:
    """Parse GitHub repository URLs including .git and /tree/branch/subpath variants."""
    raw = target.strip()
    # Accept shorthand owner/repo only if it doesn't look like an existing local path
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", raw) and not Path(raw).exists():
        owner, repo = raw.split("/", 1)
        repo = repo[:-4] if repo.endswith(".git") else repo
        canonical = f"https://github.com/{owner}/{repo}"
        return GitHubTarget(
            owner=owner,
            repo=repo,
            clone_url=f"{canonical}.git",
            canonical_url=canonical,
        )

    m = re.match(
        r"^https?://(?:www\.)?github\.com/([^/]+)/([^/?#]+?)(?:\.git)?(?:/tree/([^/?#]+)(?:/(.*?))?)?/?(?:\?.*)?(?:#.*)?$",
        raw,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    owner, repo, branch, subpath = m.group(1), m.group(2), m.group(3), m.group(4)
    if repo.endswith(".git"):
        repo = repo[:-4]
    canonical = f"https://github.com/{owner}/{repo}"
    return GitHubTarget(
        owner=owner,
        repo=repo,
        branch=branch,
        subpath=subpath.strip("/") if subpath else None,
        clone_url=f"{canonical}.git",
        canonical_url=canonical,
    )


def _is_remote_url(target: str) -> bool:
    t = target.strip().lower()
    return (
        t.startswith("http://")
        or t.startswith("https://")
        or t.startswith("git@")
        or t.startswith("ssh://")
        or parse_github_url(target) is not None
    )


def _sanitize_key(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:120]


def _git_branch_and_commit(repo_dir: Path) -> tuple[str, str]:
    branch = "HEAD"
    commit = "local"
    try:
        res_b = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res_b.returncode == 0 and res_b.stdout.strip():
            branch = res_b.stdout.strip()
        res_c = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res_c.returncode == 0 and res_c.stdout.strip():
            commit = res_c.stdout.strip()
    except Exception:
        pass
    return branch, commit


def _try_git_clone(
    clone_url: str,
    dest_dir: Path,
    branch: Optional[str] = None,
    timeout: int = CLONE_TIMEOUT_SEC,
) -> tuple[bool, str]:
    cmd = ["git", "clone", "--depth", "1", "--single-branch"]
    if branch:
        cmd.extend(["--branch", branch])
    cmd.extend([clone_url, str(dest_dir)])

    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        if res.returncode == 0:
            return True, ""
        err = (res.stderr or res.stdout or "git clone failed").strip()
        return False, err
    except FileNotFoundError:
        return False, "git executable not found"
    except subprocess.TimeoutExpired:
        return False, f"git clone timed out after {timeout}s"
    except Exception as exc:
        return False, str(exc)


def _download_github_zip(gh: GitHubTarget, dest_dir: Path) -> str:
    """Download and extract a GitHub archive zip into dest_dir. Returns branch/ref used."""
    token = os.getenv("GITHUB_TOKEN", "").strip()
    headers = {
        "User-Agent": "RepoVera/1.0",
        "Accept": "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    candidates: list[tuple[str, str]] = []
    if gh.branch:
        candidates.append((gh.branch, f"https://github.com/{gh.owner}/{gh.repo}/archive/refs/heads/{gh.branch}.zip"))
        candidates.append((gh.branch, f"https://github.com/{gh.owner}/{gh.repo}/archive/refs/tags/{gh.branch}.zip"))
        candidates.append((gh.branch, f"https://api.github.com/repos/{gh.owner}/{gh.repo}/zipball/{gh.branch}"))
    else:
        candidates.append(("HEAD", f"https://github.com/{gh.owner}/{gh.repo}/archive/HEAD.zip"))
        candidates.append(("main", f"https://github.com/{gh.owner}/{gh.repo}/archive/refs/heads/main.zip"))
        candidates.append(("master", f"https://github.com/{gh.owner}/{gh.repo}/archive/refs/heads/master.zip"))
        candidates.append(("HEAD", f"https://api.github.com/repos/{gh.owner}/{gh.repo}/zipball"))

    last_error = "Unknown archive download error"
    for ref_name, url in candidates:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=CLONE_TIMEOUT_SEC) as resp:
                data = resp.read()
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = zf.namelist()
                if not names:
                    raise RepoIngestionError("Downloaded archive is empty.")
                top_prefix = names[0].split("/", 1)[0]
                dest_dir.mkdir(parents=True, exist_ok=True)
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    rel = member.filename
                    if top_prefix and rel.startswith(top_prefix + "/"):
                        rel = rel[len(top_prefix) + 1 :]
                    if not rel or ".." in Path(rel).parts:
                        continue
                    out_path = dest_dir / rel
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member) as src, open(out_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            return ref_name
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                last_error = f"Repository or branch not found (HTTP 404): {gh.canonical_url}"
                continue
            if exc.code == 403:
                last_error = (
                    "GitHub rate limit or access denied (HTTP 403). "
                    "Set GITHUB_TOKEN in .env or ensure the repository is public."
                )
                break
            if exc.code == 401:
                last_error = "Authentication failed (HTTP 401); check GITHUB_TOKEN or repository visibility."
                break
            last_error = f"HTTP {exc.code} while downloading {url}"
        except urllib.error.URLError as exc:
            last_error = f"Network error while fetching {url}: {exc.reason}"
        except zipfile.BadZipFile:
            last_error = f"Invalid zip archive returned from {url}"

    raise RepoIngestionError(last_error)


def _is_binary_file(path: Path) -> bool:
    ext = path.suffix.lower()
    if ext in BINARY_EXTENSIONS:
        return True
    name_lower = path.name.lower()
    if name_lower.endswith(".min.js") or name_lower.endswith(".min.css"):
        return True
    try:
        with open(path, "rb") as fh:
            chunk = fh.read(1024)
        if b"\x00" in chunk:
            return True
    except OSError:
        return True
    return False


def walk_repo(
    scan_dir: Path,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_files: int = MAX_FILES,
) -> tuple[list[str], list[str], dict[str, int]]:
    """Walk scan_dir applying ignore rules, binary filter, size limit, and file cap."""
    files: list[str] = []
    warnings: list[str] = []
    stats = {"total_seen": 0, "skipped_large": 0, "skipped_binary": 0}
    capped = False

    for root, dirs, filenames in os.walk(scan_dir):
        # Prune ignored directories in place, sorted for determinism
        dirs[:] = sorted(
            d for d in dirs
            if d not in IGNORE_DIRS
            and not d.endswith(".egg-info")
            and not (d.startswith(".") and d not in {".github"})
        )
        for fname in sorted(filenames):
            fpath = Path(root) / fname
            stats["total_seen"] += 1
            try:
                size = fpath.stat().st_size
            except OSError:
                continue
            if size > max_file_bytes:
                stats["skipped_large"] += 1
                continue
            if _is_binary_file(fpath):
                stats["skipped_binary"] += 1
                continue
            rel = fpath.relative_to(scan_dir).as_posix()
            files.append(rel)
            if len(files) >= max_files:
                capped = True
                break
        if capped:
            break

    if capped:
        warnings.append(
            f"Repository capped at {max_files} files ({stats['total_seen']}+ files scanned); remaining files were skipped."
        )
    if stats["skipped_large"] > 0:
        warnings.append(
            f"Skipped {stats['skipped_large']} file(s) exceeding {max_file_bytes // 1024} KB."
        )
    return files, warnings, stats


def ingest_repository(
    target: str,
    repos_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[str, int, str], None]] = None,
) -> IngestResult:
    """Load a local directory or remote Git/GitHub repository and walk its source files."""
    target = (target or "").strip()
    if not target:
        raise RepoIngestionError("Repository path or URL cannot be empty.")

    if progress_cb:
        progress_cb("cloning", 5, f"Preparing {target}")

    gh = parse_github_url(target)
    is_remote = _is_remote_url(target)

    if not is_remote:
        local_path = Path(target).expanduser().resolve()
        if not local_path.exists() or not local_path.is_dir():
            raise RepoIngestionError(f"Local directory does not exist: {target}")
        branch, commit = _git_branch_and_commit(local_path)
        files, warnings, stats = walk_repo(local_path)
        if not files:
            raise RepoIngestionError(f"No indexable source files found in {local_path}")
        cache_key = _sanitize_key(f"local__{local_path.name}__{branch}__{commit}")
        return IngestResult(
            source=str(local_path),
            root_dir=local_path,
            scan_dir=local_path,
            files=files,
            repo_name=local_path.name,
            branch=branch,
            commit=commit,
            cache_key=cache_key,
            is_remote=False,
            warnings=warnings,
            total_seen_files=stats["total_seen"],
            skipped_large=stats["skipped_large"],
            skipped_binary=stats["skipped_binary"],
        )

    # Remote repository
    if repos_dir is None:
        temp_root = Path(tempfile.mkdtemp(prefix="repovera_repo_"))
        temp_dir: Optional[Path] = temp_root
        dest_dir = temp_root / "repo"
    else:
        repos_dir.mkdir(parents=True, exist_ok=True)
        slug = _sanitize_key(f"{gh.owner}__{gh.repo}__{gh.branch or 'default'}" if gh else target)
        dest_dir = repos_dir / slug
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        temp_dir = None

    clone_url = gh.clone_url if gh else target
    branch_hint = gh.branch if gh else None

    if progress_cb:
        progress_cb("cloning", 12, f"Cloning {clone_url}...")

    ok, git_err = _try_git_clone(clone_url, dest_dir, branch=branch_hint, timeout=CLONE_TIMEOUT_SEC)
    warnings: list[str] = []
    used_zip = False

    if not ok:
        if dest_dir.exists():
            shutil.rmtree(dest_dir, ignore_errors=True)
        if gh is None:
            raise RepoIngestionError(f"Failed to clone repository: {git_err}")
        if progress_cb:
            progress_cb("cloning", 16, "Git clone unavailable; downloading GitHub archive...")
        try:
            ref_used = _download_github_zip(gh, dest_dir)
            used_zip = True
            branch = gh.branch or ref_used
            commit = "zip"
        except RepoIngestionError as zip_err:
            raise RepoIngestionError(
                f"Could not ingest {target}. Git error: {git_err}. Archive error: {zip_err}"
            ) from zip_err
    else:
        branch, commit = _git_branch_and_commit(dest_dir)
        if gh and gh.branch:
            branch = gh.branch

    scan_dir = dest_dir
    if gh and gh.subpath:
        candidate = (dest_dir / gh.subpath).resolve()
        try:
            candidate.relative_to(dest_dir.resolve())
        except ValueError as exc:
            raise RepoIngestionError(f"Invalid subpath in URL: {gh.subpath}") from exc
        if not candidate.exists() or not candidate.is_dir():
            raise RepoIngestionError(f"Subpath '{gh.subpath}' not found in repository.")
        scan_dir = candidate

    files, walk_warnings, stats = walk_repo(scan_dir)
    warnings.extend(walk_warnings)
    if used_zip:
        warnings.append("Ingested via GitHub zip archive fallback.")
    if not files:
        raise RepoIngestionError(f"No indexable source files found in {target}")

    repo_name = f"{gh.owner}/{gh.repo}" if gh else Path(clone_url).stem
    sub_suffix = f"__{gh.subpath}" if (gh and gh.subpath) else ""
    cache_key = _sanitize_key(f"{repo_name}__{branch}__{commit}{sub_suffix}")

    return IngestResult(
        source=gh.canonical_url if gh else target,
        root_dir=dest_dir,
        scan_dir=scan_dir,
        files=files,
        repo_name=repo_name,
        branch=branch,
        commit=commit,
        cache_key=cache_key,
        is_remote=True,
        warnings=warnings,
        total_seen_files=stats["total_seen"],
        skipped_large=stats["skipped_large"],
        skipped_binary=stats["skipped_binary"],
        temp_dir=temp_dir,
    )
