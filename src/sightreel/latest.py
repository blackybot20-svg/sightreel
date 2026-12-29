"""The video that was just saved, and direct links to a video file.

Looks only at names, times and sizes of video files in the folders where browsers, phones and screen recorders put them."""

import hashlib
import mimetypes
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__
from .util import clock, die

# no .ts: on a programmer's desktop that is TypeScript
KINDS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".mts", ".m2ts", ".3gp"}
KINDS |= {".3g2", ".wmv", ".flv", ".ogv"}
RUNNING = (".crdownload", ".part", ".partial", ".download", ".opdownload", ".tmp")  # downloads under way
RECENT = 60  # minutes
FRESH = 120  # a file changed this many seconds ago may still be growing
MOST_BYTES = 2_000_000_000
SAVE_IT = (
    "save it with the site's own button, or record your own screen while it plays, then use `latest` as the "
    "file name"
)


# ---- the newest video


def _asked(name, home):
    """a folder of the user as the Linux desktop names it, in the user's own language. None when it can't be told"""
    if not sys.platform.startswith("linux") or not shutil.which("xdg-user-dir"):
        return None
    try:
        p = subprocess.run(["xdg-user-dir", name], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    d = p.stdout.strip()
    # it answers with the home folder itself when nothing is set, and that is no place to look around in
    return d if d and os.path.realpath(d) != os.path.realpath(home) else None


def usual_folders(home=None):
    """where a saved or recorded video ends up on a Mac, a Windows PC and Linux. only these, nothing below them"""
    home = home or os.path.expanduser("~")
    tops = [home]
    cloud = os.environ.get("OneDrive")  # Windows often keeps Desktop and Pictures in there
    if cloud and os.path.isdir(cloud):
        tops.append(cloud)
    sets = [
        {k: os.path.join(t, k) for k in ("Downloads", "Desktop", "Movies", "Videos", "Pictures")}
        for t in tops
    ]
    told = dict(Downloads="DOWNLOAD", Desktop="DESKTOP", Videos="VIDEOS", Pictures="PICTURES")
    told = {k: _asked(x, home) for k, x in told.items()}
    sets.append({k: d for k, d in told.items() if d})
    out = []
    for s in sets:
        for k, d in s.items():
            if k != "Pictures":
                out.append(d)
            under = dict(
                Movies=["Screen Recordings"],
                Videos=["Screen Recordings", "Captures", "Screencasts"],
                Pictures=["Screenshots", "Screen Recordings"],
            )
            out += [os.path.join(d, q) for q in under.get(k, ())]
    seen, keep = set(), []
    for d in out:
        r = os.path.realpath(d)
        if r not in seen:
            seen.add(r)
            keep.append(d)
    return keep


def _hidden(name, st):
    return (
        name.startswith(".")
        or bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_HIDDEN", 2))
        or bool(getattr(st, "st_flags", 0) & getattr(stat, "UF_HIDDEN", 0x8000))
    )


def _changed(st):
    """time of change. a file copied on Windows keeps its old time, but there the time it was made is known too"""
    return max(st.st_mtime, getattr(st, "st_birthtime", st.st_ctime)) if os.name == "nt" else st.st_mtime


def _look(folder):
    """(video files as (time, size, path), video files that are still being downloaded) directly in one folder"""
    files, running = [], []
    with os.scandir(folder) as it:
        for e in it:
            root, ext = os.path.splitext(e.name)
            under_way = ext.lower() in RUNNING and os.path.splitext(root)[1].lower() in KINDS
            if not under_way and ext.lower() not in KINDS:
                continue
            try:
                st = e.stat()
            except OSError:
                continue
            if _hidden(e.name, st):
                continue
            if under_way:
                running.append((_changed(st), root, e.path))
            elif stat.S_ISREG(st.st_mode):
                files.append((_changed(st), st.st_size, e.path))
    names = {r for _, r, _ in running}
    # Firefox keeps an empty file under the final name while the part file grows
    return [f for f in files if f[1] and os.path.basename(f[2]) not in names], [(t, p) for t, _, p in running]


def find(folder=None, home=None, wait=1.0):
    """the videos in the usual places (or in one folder), newest first.
    dict: files [(time, size, path)], growing [path], looked [folder], refused [folder]"""
    if folder:
        folder = os.path.abspath(os.path.expanduser(folder))
        if not os.path.isdir(folder):
            die(f"no such folder: {folder}")
    files, growing, looked, refused = [], [], [], []
    now = time.time()
    for d in [folder] if folder else usual_folders(home):
        try:
            got, running = _look(d)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            refused.append(d)
            continue
        looked.append(d)
        files += got
        growing += [p for t, p in running if now - t < FRESH]
    if any(now - t < FRESH for t, _, _ in files):  # a recorder may still be writing: look twice
        time.sleep(wait)
        same = []
        for t, size, p in files:
            if now - t < FRESH:
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if (_changed(st), st.st_size) != (t, size):
                    growing.append(p)
                    continue
            same.append((t, size, p))
        files = same
    files.sort(key=lambda f: (-f[0], f[2]))
    return dict(files=files, growing=growing, looked=looked, refused=refused)


def age(s):
    s = max(0, s)
    if s < 90:
        return f"{s:.0f} s ago"
    if s < 90 * 60:
        return f"{s / 60:.0f} min ago"
    if s < 36 * 3600:
        return f"{s / 3600:.0f} hours ago"
    return f"{s / 86400:.0f} days ago"


def size_text(n):
    return f"{n / 1e6:.1f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"


def refused_text(got):
    """one line on folders that the system keeps shut, or nothing"""
    if not got["refused"]:
        return ""
    how = (
        " On a Mac: System Settings, Privacy & Security, Files and Folders, allow them for the app that runs this "
        "(the terminal or the assistant), then start that app again."
        if sys.platform == "darwin"
        else ""
    )
    return (
        "the system refused access to "
        + ", ".join(got["refused"])
        + f", so a video there is not seen.{how} Or give the path of the file."
    )


def nothing_text(got, within=None):
    """why there is no video to give, and where it was looked for"""
    s = "no video file" + (f" changed in the last {within:g} minutes" if within else "")
    s += (
        " in " + ", ".join(got["looked"])
        if got["looked"]
        else " found: none of the usual folders could be read"
    )
    if got["growing"]:
        s += f". {still_text(got)}"
    if got["refused"]:
        s += ". " + refused_text(got)
    return s + (
        ""
        if got["refused"]
        else ". Give another place with `sightreel latest --folder DIR`, or the path itself"
    )


def still_text(got):
    n = len(got["growing"])
    return (
        f"left out, still being saved: {', '.join(os.path.basename(p) for p in got['growing'][:3])}"
        + (f" and {n - 3} more" if n > 3 else "")
        + ". wait until it is done and run this again"
    )


def length(path):
    """seconds, or None when the file can't be opened"""
    try:
        p = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True,
            text=True,
        )
        return float(p.stdout.strip())
    except FileNotFoundError:
        die("ffprobe is not installed or not on PATH. Install FFmpeg 5.1 or newer, then try again")
    except ValueError:
        return None


def describe(f):
    t, size, path = f
    d = length(path)
    how = f"{clock(d)}{' s' if d < 60 else ''} long" if d is not None else "length unknown: it doesn't open"
    return f"changed {age(time.time() - t)}, {how}, {size_text(size)}"


def choose(folder=None, within=None):
    """the newest video and everything found on the way. stops with the reason when there is none"""
    got = find(folder)
    if within:
        got["files"] = [f for f in got["files"] if time.time() - f[0] <= within * 60]
    if not got["files"]:
        die(nothing_text(got, within))
    return got


# ---- a direct link


class _OnlyHttps(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise urllib.error.URLError("the link leads on to an address that is not https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url):
    """an answer to a plain request: no cookies, no sign-in"""
    q = urllib.request.Request(
        url, headers={"User-Agent": f"sightreel/{__version__}", "Accept": "video/*, audio/*"}
    )
    return urllib.request.build_opener(_OnlyHttps).open(q, timeout=30)


def is_link(s):
    return bool(re.match(r"[a-z][a-z0-9+.-]*://", s, re.I))


def _file_name(url, kind):
    p = urllib.parse.unquote(urllib.parse.urlsplit(url).path)
    root, ext = os.path.splitext(os.path.basename(p))
    if not re.fullmatch(r"\.[a-z0-9]{2,4}", ext.lower()):
        ext = mimetypes.guess_extension(kind) or ""
    root = re.sub(r"[^\w.-]+", "-", root).strip("-.")[:60] or "video"
    return f"{root}-{hashlib.sha1(url.encode()).hexdigest()[:8]}{ext}"


def download(url, most=MOST_BYTES):
    """a plain video or sound file from an https address into the temp folder. gives its path"""
    u = urllib.parse.urlsplit(url)
    if u.scheme.lower() != "https":
        die(f"only https links to a video file are taken, not {u.scheme}://")
    if u.username or u.password:
        die("a link with a name or password in it is not taken: there is no sign-in here")
    folder = os.path.join(
        os.environ.get("SIGHTREEL_OUT") or os.path.join(tempfile.gettempdir(), "sightreel"), "links"
    )
    os.makedirs(folder, exist_ok=True)
    mark = f"-{hashlib.sha1(url.encode()).hexdigest()[:8]}"
    for name in os.listdir(folder):
        if os.path.splitext(name)[0].endswith(mark) and not name.endswith(".part"):
            p = os.path.join(folder, name)
            print(f"downloaded {age(time.time() - os.path.getmtime(p))}, using that copy")
            return p
    try:
        r = _open(url)
    except urllib.error.HTTPError as e:
        why = "it wants a sign-in or refuses programs" if e.code in (401, 403) else "no file there"
        die(f"the link answered {e.code}: {why}. {SAVE_IT}")
    except (OSError, ValueError) as e:  # URLError is an OSError
        die(f"the link can't be opened: {getattr(e, 'reason', e)}")
    with r:
        kind = r.headers.get_content_type()
        if kind in ("text/html", "application/xhtml+xml"):
            die(f"this is a page and not a video file. {SAVE_IT}")
        if not kind.startswith(("video/", "audio/")) or re.search("mpegurl|scpls|dash", kind):
            die(f"this is not a plain video file, the site calls it {kind}. {SAVE_IT}")
        size = int(r.headers.get("Content-Length") or 0)
        if size > most:
            die(f"the file is {size_text(size)}, more than the limit of {size_text(most)}")
        if size > shutil.disk_usage(folder).free - 200_000_000:
            die(f"the file is {size_text(size)}, too big for the free space in {folder}")
        path = os.path.join(folder, _file_name(url, kind))
        part = f"{path}.{os.getpid()}.part"
        n, why = 0, None
        try:
            with open(part, "wb") as f:
                while b := r.read(1 << 20):
                    # a playlist or a page under a false name would send the reader on to other addresses
                    if not n and re.fullmatch(rb"[\t\r\n -~]+", b[:64]):
                        why = f"this is text and not a video file. {SAVE_IT}"
                        break
                    n += len(b)
                    if n > most:
                        why = f"the file is bigger than the limit of {size_text(most)}"
                        break
                    f.write(b)
            if not why and (not n or size and n < size):
                why = "the download broke off. try again"
            if not why:
                os.replace(part, path)
        except OSError as e:
            why = f"the download broke off: {e}"
        finally:
            if os.path.exists(part):
                os.remove(part)
    if why:
        die(why)
    print(f"downloaded {size_text(n)}")
    return path


def resolve(name):
    """the FILE of a command: a path, `latest`, or a direct link. says which file it took"""
    if name == "latest":
        got = choose()
        path = got["files"][0][2]
        print(f"latest: {path}\n  {describe(got['files'][0])}")
        others = sum(time.time() - f[0] <= RECENT * 60 for f in got["files"][1:])
        if others:
            print(f"  {others} more changed in the last hour: `sightreel latest --list` shows them")
        if time.time() - got["files"][0][0] > RECENT * 60:
            print("  that is not recent: ask whether this is the one, or whether it was saved somewhere else")
        for s in (still_text(got) if got["growing"] else "", refused_text(got)):
            if s:
                print("  " + s)
        return path
    if is_link(name) and not os.path.exists(name):
        path = download(name)
        print(f"file: {path}")
        return path
    return name
