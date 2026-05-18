from pathlib import Path
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = [".md", ".pdf"]

EXCLUDED_DIRS = {
    ".github",
    "tests",
    "test",
    "__pycache__",
    "node_modules"
}

IGNORED_FILES = {
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "RELEASE_HEAD.md",
    "ISSUES.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "LICENSE"
}


def read_markdown_file(file_path):

    encodings = ["utf-8", "latin-1"]

    for encoding in encodings:

        try:
            with open(file_path, "r", encoding=encoding) as file:
                return file.read()

        except UnicodeDecodeError:
            continue

        except Exception:
            return None

    return None


def read_pdf_file(file_path):

    text = []

    try:
        reader = PdfReader(file_path)

        for page in reader.pages:

            content = page.extract_text()

            if content:
                text.append(content)

        return "\n".join(text)

    except Exception as e:
        print(f"Error reading PDF {file_path}: {e}")
        return None


def load_documents(data_dir="data/raw"):

    documents = []

    data_path = Path(data_dir)

    for file_path in data_path.rglob("*"):

        if any(part in EXCLUDED_DIRS for part in file_path.parts):
            continue

        if not file_path.is_file():
            continue

        if file_path.name in IGNORED_FILES:
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        text = None

        if file_path.suffix.lower() == ".md":
            text = read_markdown_file(file_path)

        elif file_path.suffix.lower() == ".pdf":
            text = read_pdf_file(file_path)

        if not text:
            continue

        documents.append({
            "content": text,
            "source": str(file_path),
            "file_name": file_path.name,
            "file_type": file_path.suffix.lower()
        })

    return documents