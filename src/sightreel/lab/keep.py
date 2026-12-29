"""Code that proved itself stays: a shelf of your own blocks, in the user's home folder."""

import ast
import datetime
import os
import re


def shelf():
    d = os.environ.get("SIGHTREEL_BLOCKS") or os.path.join(os.path.expanduser("~"), ".sightreel", "blocks")
    os.makedirs(d, exist_ok=True)
    return d


def keep(path, name, answers, checked):
    """puts a script with a function on the shelf. name: letters_and_digits. answers: the kind of question it solves, in one line.
    checked: how you know that it works (a known truth, a second way). Without that it is not worth keeping"""
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name):
        raise ValueError("name: small letters, digits and _")
    if len(checked.strip()) < 12:
        raise ValueError("say how it was checked")
    code = open(path).read()
    fns = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    if not fns:
        raise ValueError("the script needs at least one function")
    head = f'"""{answers.strip()}\n\nchecked: {checked.strip()}\nkept: {datetime.date.today()}\n"""\n'
    if ast.get_docstring(ast.parse(code)) is not None:
        first = ast.parse(code).body[0]
        code = "\n".join(code.split("\n")[first.end_lineno :])
    out = os.path.join(shelf(), name + ".py")
    with open(out, "w") as f:
        f.write(head + code)
    return out


def blocks():
    """[(name, what it answers, its functions, how it was checked)]"""
    out = []
    for n in sorted(os.listdir(shelf())):
        if not n.endswith(".py"):
            continue
        try:
            tree = ast.parse(open(os.path.join(shelf(), n)).read())
        except SyntaxError:
            continue
        doc = (ast.get_docstring(tree) or "").split("\n")
        fns = [
            f"{f.name}({', '.join(a.arg for a in f.args.args)})"
            for f in tree.body
            if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")
        ]
        out.append((n[:-3], doc[0], fns, next((d[9:] for d in doc if d.startswith("checked: ")), "")))
    return out
