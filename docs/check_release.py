"""Check MCF documentation inputs or the freshly rendered HTML from the repository root."""
import ast
import re
import sys
import textwrap
from pathlib import Path
from html.parser import HTMLParser

root = Path(__file__).resolve().parents[1]
src = root / "docs/source"
pages = {p.resolve(): p.read_text(encoding="utf-8") for p in src.rglob("*.rst")
         if "generated" not in p.relative_to(src).parts}
modules = {p.stem: ast.parse(p.read_bytes()) for p in (root / "mcf").glob("*.py")}
names = {}
for mod in ("mcf_main", "example_data", "optpolicy_main", "reporting", "mcf_llm"):
    for node in modules[mod].body:
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, ast.FunctionDef):
                    key = node.name if method.name == "__init__" else node.name + "." + method.name
                    names[key] = method.args
        if isinstance(node, ast.FunctionDef) and node.name == "example_data":
            names[node.name] = node.args

def require(ok, msg):
    if not ok:
        raise SystemExit(msg)

labels = {lab for t in pages.values() for lab in re.findall(r"^\.\. _([^:\n]+):", t, re.M)}
blocks = calls = 0
for p, text in pages.items():
    for role, raw in re.findall(r":(doc|ref):`([^`]+)`", text):
        key = raw.split("<")[-1].rstrip(">")
        where = src if key.startswith("/") else p.parent
        valid = key in labels if role == "ref" else (where/(key.lstrip("/") + ".rst")).resolve() in pages
        require(valid, f"{p.name}: unknown {role} {key}")
    for m in re.finditer(r"(?m)^([ \t]*)\.\. (?:code-block|code|sourcecode)::[ \t]*python[ \t]*$", text):
        lines = []
        for line in text[m.end():].splitlines():
            if line.strip() and len(line)-len(line.lstrip()) <= len(m[1]):
                break
            lines.append(line)
        blocks += 1
        tree = ast.parse(textwrap.dedent("\n".join(lines)), filename=f"{p} block {blocks}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names:
                args = names[node.func.id]
                unknown = {x.arg for x in node.keywords if x.arg} - {x.arg for x in args.args+args.kwonlyargs}
                require(not unknown, f"{p.name}: unknown keywords {unknown}")
                calls += 1
    for item in re.findall(r"examples/([\w]+\.py)", text):
        if p.name != "changelog.rst":
            require((root/"examples"/item).is_file(), f"Missing {item}")
toc = set()
for p, text in pages.items():
    for block in re.split(r'(?m)^\.\. toctree::.*$', text)[1:]:
        for line in block.splitlines():
            if not line.strip() or line.strip().startswith(":"):
                continue
            if not line.startswith(" "):
                break
            toc.add((p.parent / line.strip().removesuffix(".rst")).with_suffix(".rst").resolve())
require(toc == set(pages)-{src/"index.rst"}, f"Navigation mismatch {toc ^ (set(pages)-{src/'index.rst'})}")
examples = {p.name for p in (root/"examples").glob("*.py")}
for file in examples:
    ast.parse((root/"examples"/file).read_bytes())
linked = set(re.findall(r"examples/([\w]+\.py)", pages[src/"user_guide.rst"]))
require(examples == linked and len(linked) == 17, f"Example mismatch {examples ^ linked}")
methods = re.findall(r"(?m)^ +~(\w+\.\w+)$", pages[src/"python_api.rst"])
require("OptimalPolicy.predict_regions" in methods and "McfLlm.report" in methods, "Missing API entries")
require(set(methods) <= set(names), f"Unknown methods {set(methods)-set(names)}")
print(f"{len(pages)} pages, {blocks} Python blocks, {calls} calls, {len(methods)} methods, {len(linked)} example links checked.")
if "--html" in sys.argv:
    class Text(HTMLParser):
        def handle_data(self, data):
            self.parts.append(data)
    def read(p):
        parser = Text()
        parser.parts = []
        parser.feed(p.read_text(encoding="utf-8"))
        return "".join(parser.parts)
    site = root/"docs/build/html"
    for p in pages:
        require((site / p.relative_to(src).with_suffix(".html")).is_file(), f"Not built: {p}")
    api = read(site/"python_api.html")
    for term in ("p_ba_se_method", "var_x_name_ba", "OptimalPolicyVersions", "predict_regions", "McfLlm"):
        require(term in api, f"Missing API text: {term}")
    generated = list((site/"generated").glob("*.html"))
    for method in methods:
        matches = [p for p in generated if p.stem.endswith(method)]
        require(len(matches)==1 and method.split(".")[-1] in read(matches[0]), f"Check API page {method}")
    print("Rendered pages and method names verified.")

