import argparse
import re
import shutil
from pathlib import Path
import nbformat
from nbconvert import HTMLExporter, MarkdownExporter
from nbconvert.preprocessors import ExecutePreprocessor
from nbconvert.writers import FilesWriter
from traitlets.config import Config


NB_PATH = Path(__file__).parent
DOCS_PATH = NB_PATH.parent
IMAGE_PATH = DOCS_PATH / "img"
PROJECT_PATH = DOCS_PATH.parent


def parse_args() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-e", "--execute", action="store_true",
    )
    return vars(parser.parse_args())


def export(
        nb_file: Path,
        out_file: Path = DOCS_PATH,
        img_path: Path = IMAGE_PATH,
        markdown: bool = False,
        execute: bool = False,
):
    nb = nbformat.read(nb_file, as_version=4)

    if execute:
        ep = ExecutePreprocessor(timeout=600, kernel_name="python3")
        ep.preprocess(nb, {"metadata": {"path": str(nb_file.parent)}})

    c = Config()
    c.TagRemovePreprocessor.enabled = True
    c.TagRemovePreprocessor.remove_cell_tags = {"hidden"}
    c.TagRemovePreprocessor.remove_input_tags = {"hide_code"}
    if markdown:
        c.ExtractOutputPreprocessor.enabled = True
    c.HTMLExporter.exclude_input_prompt = True   # no "In [1]:"
    c.HTMLExporter.exclude_output_prompt = True  # no "Out[1]:"

    if markdown:
        exporter = MarkdownExporter(config=c)
    else:
        exporter = HTMLExporter(config=c, template_name="lab")
    body, resources = exporter.from_notebook_node(nb, resources={"output_files_dir": img_path})

    body = re.sub(r"<script\b[^>]*>.*?</script>", "", body, flags=re.S | re.I)

    if markdown:
        body = body.replace(
            str(img_path),
            str(img_path.relative_to(out_file.parent)),
        )

    #out_file.parent.mkdir(parents=True, exist_ok=True)
    #out_file.write_text(body)
    FilesWriter(build_directory=str(out_file.parent)).write(body, resources, notebook_name=out_file.stem)


def main(
        execute: bool
):
    shutil.rmtree(IMAGE_PATH)
    export(NB_PATH / "readme.ipynb", DOCS_PATH / "index.html", execute=execute)
    export(NB_PATH / "readme.ipynb", PROJECT_PATH / "README.md", execute=execute, markdown=True)


if __name__ == "__main__":
    main(**parse_args())
