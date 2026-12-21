"""GREEN TRACE — Çevrimdışı GitHub Tarzı Kod ve Dosya Gezgini."""

import ast
from pathlib import Path
import re

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
IGNORED_NAMES = {
    ".git",
    ".streamlit",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".DS_Store",
    ".idea",
    ".vscode",
    ".pytest_cache",
    ".mypy_cache",
}
IGNORED_SUFFIXES = {".pyc", ".pyo"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
CSV_RAW_PREVIEW_LINES = 200
MAX_TEXT_PREVIEW_BYTES = 500 * 1024
PRIORITY_PY = ("model.py", "app.py", "code_viewer.py")

LANG_BY_SUFFIX = {
    ".py": "python",
    ".md": "markdown",
    ".txt": "text",
    ".csv": "text",
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sh": "bash",
    ".bat": "batch",
    ".ps1": "powershell",
    ".ini": "ini",
    ".cfg": "ini",
    ".html": "html",
    ".css": "css",
    ".js": "javascript",
}
LANG_BY_NAME = {
    ".gitignore": "text",
    ".python-version": "text",
}

TYPE_LABEL_BY_SUFFIX = {
    ".py": "Python Kaynak Kodu",
    ".md": "Markdown Dokümanı",
    ".csv": "CSV Veri Seti",
    ".txt": "Metin Dosyası",
    ".json": "JSON Dosyası",
    ".toml": "TOML Yapılandırma",
    ".yaml": "YAML Yapılandırma",
    ".yml": "YAML Yapılandırma",
}

FILE_URL_LINK_RE = re.compile(r"\[([^\]]+)\]\(file:///[^)]+\)")


def _is_within_root(path: Path) -> bool:
    """Sembolik bağlantıları (symlink) dışlar ve yolun ROOT içinde kaldığını doğrular."""
    try:
        if path.is_symlink():
            return False
        return path.resolve().is_relative_to(ROOT)
    except OSError:
        return False


def _safe_size(path: Path) -> int:
    """Dosya boyutunu hata fırlatmadan güvenli biçimde döndürür."""
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _is_ignored(path: Path) -> bool:
    """Sanal ortam, Git, symlink ve önbellek dosya/klasörlerini filtreler."""
    if not _is_within_root(path):
        return True
    return path.name in IGNORED_NAMES or path.suffix.lower() in IGNORED_SUFFIXES


def _resolve_safe(rel_path: str) -> Path:
    """Göreli yolu ROOT içinde güvenli biçimde çözümler."""
    clean = (rel_path or "").strip().strip("/")
    if not clean:
        return ROOT
    raw_candidate = ROOT / clean
    if not _is_within_root(raw_candidate):
        return ROOT
    candidate = raw_candidate.resolve()
    if not candidate.exists():
        return ROOT
    rel_parts = candidate.relative_to(ROOT).parts
    if any(part in IGNORED_NAMES for part in rel_parts):
        return ROOT
    if candidate.suffix.lower() in IGNORED_SUFFIXES:
        return ROOT
    return candidate


def _rel_posix(path: Path) -> str:
    """ROOT'a göre POSIX biçiminde göreli yol döndürür."""
    try:
        rel = path.resolve().relative_to(ROOT)
    except ValueError:
        rel = path.relative_to(ROOT)
    return "" if str(rel) == "." else rel.as_posix()


def _format_size(num_bytes: int) -> str:
    """Dosya boyutunu okunabilir biçime (B / KB / MB) dönüştürür."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def _file_icon(path: Path) -> str:
    """Dosya türüne uygun sade emoji simgesi döndürür."""
    if path.is_dir():
        return "📁"
    suffix = path.suffix.lower()
    if suffix == ".py":
        return "🐍"
    if suffix == ".md":
        return "📖"
    if suffix == ".csv":
        return "📊"
    if suffix in IMAGE_SUFFIXES:
        return "🖼️"
    return "📄"


def _detect_language(path: Path) -> str:
    """Dosya uzantısı veya adına göre söz dizimi vurgulama dilini belirler."""
    return LANG_BY_NAME.get(path.name.lower(), LANG_BY_SUFFIX.get(path.suffix.lower(), "text"))


def _list_children(directory: Path) -> list[Path]:
    """Klasör içeriğini GitHub tarzında (önce klasörler, sonra dosyalar) sıralar."""
    try:
        entries = list(directory.iterdir())
    except OSError:
        return []
    items = [p for p in entries if not _is_ignored(p)]
    return sorted(items, key=lambda p: (not p.is_dir(), p.name.lower()))


def _scan_all_files() -> list[Path]:
    """Depodaki tüm görünür dosyaları göreli yola göre sıralı döndürür."""
    files: list[Path] = []

    def _walk(folder: Path) -> None:
        for item in _list_children(folder):
            if item.is_dir():
                _walk(item)
            elif item.is_file():
                files.append(item)

    _walk(ROOT)
    return sorted(files, key=lambda p: _rel_posix(p).lower())


def _sort_py_files(py_files: list[Path]) -> list[Path]:
    """Python dosyalarını sunum sırasına göre (model.py, app.py, ...) dizer."""
    priority_map = {name: idx for idx, name in enumerate(PRIORITY_PY)}

    def _key(path: Path) -> tuple[int, str]:
        rel = _rel_posix(path)
        return (priority_map.get(rel, len(PRIORITY_PY)), rel.lower())

    return sorted(py_files, key=_key)


def _count_lines_fast(path: Path) -> int:
    """Metin dosyasının satır sayısını hızlıca hesaplar."""
    try:
        with path.open("rb") as fh:
            data = fh.read()
        if not data:
            return 0
        count = data.count(b"\n")
        return count if data.endswith(b"\n") else count + 1
    except OSError:
        return 0


def _first_docstring_line(path: Path) -> str:
    """Bir .py dosyasının modül docstring'inin ilk satırını güvenli okur."""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        doc = ast.get_docstring(tree)
        if doc:
            return doc.strip().splitlines()[0][:72]
    except (OSError, UnicodeDecodeError, SyntaxError):
        pass
    return "Python Kaynak Kodu"


def _entry_summary(path: Path) -> str:
    """Klasör tablosunun orta sütununda gösterilecek kısa açıklamayı döndürür."""
    if path.is_dir():
        count = len(_list_children(path))
        return f"{count} öğe"
    suffix = path.suffix.lower()
    if suffix == ".py":
        return _first_docstring_line(path)
    if suffix in IMAGE_SUFFIXES:
        return f"{suffix.lstrip('.').upper()} Görseli"
    if path.name == ".gitignore":
        return "Git Hariç Tutma Kuralları"
    if path.name == ".python-version":
        return "Python Sürüm Dosyası"
    return TYPE_LABEL_BY_SUFFIX.get(suffix, "Proje Dosyası")


def _entry_meta(path: Path) -> str:
    """Satır sayısı ve/veya dosya boyutunu biçimlendirir."""
    if path.is_dir():
        return "Klasör"
    size_str = _format_size(_safe_size(path))
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return size_str
    if suffix in {".py", ".md", ".txt", ".csv", ".json", ".toml", ".yaml", ".yml"} or path.name in LANG_BY_NAME:
        lines = _count_lines_fast(path)
        return f"{lines:,} satır • {size_str}".replace(",", ".")
    return size_str


def _sanitize_markdown_links(text: str) -> str:
    """Çevrimdışı sunumda kırık file:/// yerel bağlantılarını düz metne çevirir."""
    return FILE_URL_LINK_RE.sub(lambda m: f"**`{m.group(1)}`**", text)


def _navigate(rel_path: str, mode: str = "explorer") -> None:
    """Gezgin yolunu ve görüntüleme modunu günceller."""
    st.session_state["gh_path"] = rel_path
    st.session_state["gh_mode"] = mode


def _parse_py_outline(source: str) -> list[tuple[str, int, int]]:
    """Python dosyasındaki üst düzey sınıf ve fonksiyonları (ad, başlangıç, bitiş) olarak döndürür."""
    outline: list[tuple[str, int, int]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return outline

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno
            end = node.end_lineno or start
            prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
            outline.append((f"{prefix}{node.name}() — Satır {start}–{end}", start, end))
        elif isinstance(node, ast.ClassDef):
            start = node.lineno
            end = node.end_lineno or start
            outline.append((f"class {node.name} — Satır {start}–{end}", start, end))
    return outline


def _read_csv_preview(path: Path) -> tuple[pd.DataFrame, int, str]:
    """Çift UTF-8 BOM ve ';' / ',' ayırıcılarını algılayarak CSV dosyasını güvenle yükler."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        first_line = ""
        for line in fh:
            cleaned = line.lstrip("\ufeff").strip()
            if cleaned:
                first_line = cleaned
                break
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False)
    df.columns = [str(col).lstrip("\ufeff") for col in df.columns]
    return df, len(df), sep


def _read_first_lines(path: Path, max_lines: int = CSV_RAW_PREVIEW_LINES) -> str:
    """Büyük dosyalar için diskten yalnızca ilk max_lines satırı okur."""
    chunks: list[str] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for idx, line in enumerate(fh):
            if idx >= max_lines:
                break
            chunks.append(line.lstrip("\ufeff") if idx == 0 else line)
    return "".join(chunks)


def _render_tree_dir(directory: Path, active_path: str, depth: int = 0) -> None:
    """Sol panelde klasör ve dosya ağacını çizer (Streamlit iç içe expander yasağına uyumlu)."""
    children = _list_children(directory)
    indent = " " * max(0, depth - 1)
    for item in children:
        rel = _rel_posix(item)
        if item.is_dir():
            is_expanded = active_path == rel or active_path.startswith(f"{rel}/")
            if depth == 0:
                with st.expander(f"📁 {item.name}", expanded=is_expanded):
                    _render_tree_dir(item, active_path, depth + 1)
            else:
                is_active = active_path == rel
                prefix = "▸ " if is_active else ""
                st.button(
                    f"{indent}{prefix}📁 {item.name}/",
                    key=f"gh_tree_dir_{rel}",
                    on_click=_navigate,
                    args=(rel, "explorer"),
                    type="primary" if is_active else "secondary",
                    width="stretch",
                )
                _render_tree_dir(item, active_path, depth + 1)
        else:
            is_active = active_path == rel
            prefix = "▸ " if is_active else ""
            label = f"{indent}{prefix}{_file_icon(item)} {item.name}"
            st.button(
                label,
                key=f"gh_tree_{rel}",
                on_click=_navigate,
                args=(rel, "explorer"),
                type="primary" if is_active else "secondary",
                width="stretch",
            )


def _render_header(all_files: list[Path], py_files: list[Path]) -> None:
    """Üst depo bilgi kartını ve tek tık hızlı erişim düğmelerini çizer."""
    total_py_lines = sum(_count_lines_fast(p) for p in py_files)
    defense_path = ROOT / "reports" / "DEFENSE_QA.md"

    with st.container(border=True):
        c_title, c_stats = st.columns([2.2, 1.8], vertical_alignment="center")
        with c_title:
            st.markdown(
                "### 📦 Firatkarc / green-trace\n"
                "`🌿 main` &nbsp;•&nbsp; `🔌 Çevrimdışı Sunum Modu (İnternet Gerekmez)`"
            )
        with c_stats:
            s1, s2, s3 = st.columns(3)
            s1.metric("Toplam Dosya", len(all_files))
            s2.metric(".py Dosyası", len(py_files))
            s3.metric("Python Satır", f"{total_py_lines:,}".replace(",", "."))

        quick_items: list[tuple[str, str, str, str]] = [
            ("🗂️ Kök Dizin (Tüm Dosyalar)", "", "explorer", "gh_qj_root"),
        ]
        for py_path in py_files:
            rel = _rel_posix(py_path)
            quick_items.append((f"🐍 {rel}", rel, "explorer", f"gh_qj_py_{rel}"))
        if defense_path.exists():
            quick_items.append(("📖 Savunma Rehberi", "reports/DEFENSE_QA.md", "explorer", "gh_qj_defense"))
        quick_items.append(("📜 Tüm .py Kodları Tek Sayfada", "", "all_py", "gh_qj_all_py"))

        cols_per_row = min(len(quick_items), 6)
        current_mode = st.session_state.get("gh_mode", "explorer")
        current_path = st.session_state.get("gh_path", "")

        for start in range(0, len(quick_items), cols_per_row):
            chunk = quick_items[start : start + cols_per_row]
            cols = st.columns(len(chunk))
            for col, (label, target_rel, target_mode, btn_key) in zip(cols, chunk):
                is_selected = (target_mode == "all_py" and current_mode == "all_py") or (
                    target_mode == "explorer" and current_mode == "explorer" and current_path == target_rel
                )
                col.button(
                    label,
                    key=btn_key,
                    on_click=_navigate,
                    args=(target_rel, target_mode),
                    type="primary" if is_selected else "secondary",
                    width="stretch",
                )


def _render_breadcrumbs(current_path: str) -> None:
    """Tıklanabilir GitHub tarzı klasör/dosya yolu çubuğunu çizer."""
    parts = [p for p in current_path.split("/") if p]
    if not parts:
        st.button("🏠 green-trace", key="gh_bc_root", on_click=_navigate, args=("", "explorer"), type="tertiary")
        return

    cols = st.columns(len(parts) + 1)
    cols[0].button("🏠 green-trace /", key="gh_bc_root", on_click=_navigate, args=("", "explorer"), type="tertiary")
    running: list[str] = []
    for idx, segment in enumerate(parts):
        running.append(segment)
        target = "/".join(running)
        is_last = idx == len(parts) - 1
        label = segment if is_last else f"{segment} /"
        cols[idx + 1].button(
            label,
            key=f"gh_bc_{idx}_{target}",
            on_click=_navigate,
            args=(target, "explorer"),
            type="tertiary",
            disabled=is_last,
        )


def _render_all_py_view(py_files: list[Path]) -> None:
    """Tüm .py dosyalarını tek sayfada alt alta sözdizimi vurgulamalı gösterir."""
    st.subheader("📜 Tüm Python (.py) Dosyaları Tek Sayfada")
    st.caption("İnternetsiz sunumda tek kaydırma akışıyla tüm kaynak kodlarını göstermek için hazırlanmıştır.")

    for py_path in py_files:
        rel = _rel_posix(py_path)
        size_str = _format_size(_safe_size(py_path))
        try:
            source = py_path.read_text(encoding="utf-8")
            line_count = len(source.splitlines())
            raw_bytes = source.encode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            st.error(f"`{rel}` okunamadı: {exc}")
            continue

        summary = _first_docstring_line(py_path)
        with st.container(border=True):
            h1, h2, h3 = st.columns([2.7, 0.9, 0.8], vertical_alignment="center")
            with h1:
                st.markdown(f"**🐍 `{rel}`**  \n{summary} &nbsp;•&nbsp; `{line_count} satır` &nbsp;•&nbsp; `{size_str}`")
            with h2:
                st.button(
                    "Tekli Görünüm",
                    key=f"gh_allpy_open_{rel}",
                    on_click=_navigate,
                    args=(rel, "explorer"),
                    width="stretch",
                )
            with h3:
                st.download_button(
                    "⬇️ İndir",
                    data=raw_bytes,
                    file_name=py_path.name,
                    mime="text/x-python",
                    key=f"gh_allpy_dl_{rel}",
                    width="stretch",
                )
            st.code(source, language="python", line_numbers=True)


def _render_directory_view(directory: Path, rel_dir: str) -> None:
    """GitHub tarzı klasör içerik tablosunu ve varsa altındaki README/özet dokümanını çizer."""
    with st.container(border=True):
        hdr_a, hdr_b, hdr_c = st.columns([2.2, 2.2, 0.9])
        hdr_a.markdown("**Ad**")
        hdr_b.markdown("**Açıklama**")
        hdr_c.markdown("**Boyut / Satır**")
        st.divider()

        if rel_dir:
            parent_rel = _rel_posix(directory.parent)
            p_a, p_b, p_c = st.columns([2.2, 2.2, 0.9], vertical_alignment="center")
            p_a.button(
                "⤴️ .. (Üst Klasöre Çık)",
                key=f"gh_dir_up_{rel_dir}",
                on_click=_navigate,
                args=(parent_rel, "explorer"),
                width="stretch",
            )
            p_b.caption("Üst dizine dön")
            p_c.caption("—")

        for item in _list_children(directory):
            item_rel = _rel_posix(item)
            display_name = f"{item.name}/" if item.is_dir() else item.name
            r_a, r_b, r_c = st.columns([2.2, 2.2, 0.9], vertical_alignment="center")
            r_a.button(
                f"{_file_icon(item)} {display_name}",
                key=f"gh_dir_item_{item_rel}",
                on_click=_navigate,
                args=(item_rel, "explorer"),
                width="stretch",
            )
            r_b.caption(_entry_summary(item))
            r_c.caption(_entry_meta(item))

    readme_path = directory / "README.md"
    defense_path = ROOT / "reports" / "DEFENSE_QA.md"
    if readme_path.exists():
        with st.container(border=True):
            st.markdown("#### 📖 README.md")
            st.divider()
            content = readme_path.read_text(encoding="utf-8", errors="replace")
            st.markdown(_sanitize_markdown_links(content))
    elif not rel_dir and defense_path.exists():
        with st.container(border=True):
            st.markdown("#### 📖 Proje Özeti — DEFENSE_QA.md")
            st.divider()
            content = defense_path.read_text(encoding="utf-8", errors="replace")
            st.markdown(_sanitize_markdown_links(content))


def _render_file_view(file_path: Path, rel_file: str) -> None:
    """Seçilen dosyayı türüne göre (Python, Markdown, CSV, görsel, metin) gösterir."""
    parent_rel = _rel_posix(file_path.parent)
    suffix = file_path.suffix.lower()
    size_bytes = _safe_size(file_path)
    size_str = _format_size(size_bytes)
    is_image = suffix in IMAGE_SUFFIXES
    line_count = None if is_image else _count_lines_fast(file_path)

    type_label = (
        f"{suffix.lstrip('.').upper()} Görseli"
        if is_image
        else TYPE_LABEL_BY_SUFFIX.get(suffix, _detect_language(file_path).upper())
    )
    meta_parts = [type_label]
    if line_count is not None:
        meta_parts.append(f"{line_count:,} satır".replace(",", "."))
    meta_parts.append(size_str)

    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        st.error(f"Dosya okunamadı: {exc}")
        return

    with st.container(border=True):
        c_info, c_back, c_dl = st.columns([2.8, 0.95, 0.75], vertical_alignment="center")
        with c_info:
            st.markdown(f"**{_file_icon(file_path)} `{rel_file}`**  \n{' &nbsp;•&nbsp; '.join(meta_parts)}")
        with c_back:
            st.button(
                "⬅️ Klasöre Dön",
                key=f"gh_blob_back_{rel_file}",
                on_click=_navigate,
                args=(parent_rel, "explorer"),
                width="stretch",
            )
        with c_dl:
            st.download_button(
                "⬇️ İndir",
                data=raw_bytes,
                file_name=file_path.name,
                key=f"gh_blob_dl_{rel_file}",
                width="stretch",
            )

    if suffix == ".py":
        try:
            source = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            st.warning("Bu Python dosyası UTF-8 olarak çözümlenemedi. İndir düğmesini kullanabilirsiniz.")
            return

        lines = source.splitlines()
        total_lines = len(lines)
        full_label = f"Tüm Dosya (Satır 1–{total_lines})"
        outline = _parse_py_outline(source)
        choices = {full_label: (1, total_lines)}
        for label, start, end in outline:
            choices[label] = (start, end)

        selected_section = st.selectbox(
            "🧭 Kod Haritası (Fonksiyon / Bölüm Seç)",
            options=list(choices.keys()),
            key=f"gh_py_outline_{rel_file}",
        )
        start_ln, end_ln = choices[selected_section]
        if selected_section == full_label:
            st.code(source, language="python", line_numbers=True)
        else:
            snippet = "\n".join(lines[start_ln - 1 : end_ln])
            st.caption(f"Orijinal dosya satır aralığı: **Satır {start_ln}–{end_ln}**")
            st.code(snippet, language="python", line_numbers=True)
        return

    if suffix == ".md":
        try:
            md_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            st.warning("Bu Markdown dosyası UTF-8 olarak çözümlenemedi.")
            return

        view_mode = st.radio(
            "Görünüm",
            ["👁️ Önizleme (Rendered)", "</> Ham Kod (Raw)"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"gh_md_mode_{rel_file}",
        )
        if view_mode.startswith("👁️"):
            with st.container(border=True):
                st.markdown(_sanitize_markdown_links(md_text))
        else:
            st.code(md_text, language="markdown", line_numbers=True)
        return

    if suffix == ".csv":
        csv_mode = st.radio(
            "CSV Görünümü",
            ["📋 Tablo Önizleme", f"</> Ham Metin (İlk {CSV_RAW_PREVIEW_LINES} Satır)"],
            horizontal=True,
            label_visibility="collapsed",
            key=f"gh_csv_mode_{rel_file}",
        )
        if csv_mode.startswith("📋"):
            try:
                df, row_count, sep = _read_csv_preview(file_path)
            except Exception as exc:
                st.warning(f"CSV tablo olarak okunamadı ({exc}). Ham metin görünümünü deneyebilirsiniz.")
                return

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Toplam Satır", f"{row_count:,}".replace(",", "."))
            m2.metric("Sütun Sayısı", len(df.columns))
            m3.metric("Dosya Boyutu", size_str)
            m4.metric("Ayırıcı", f"'{sep}'")

            n_rows = st.selectbox(
                "Gösterilecek ilk satır sayısı",
                [100, 500, 1000],
                index=0,
                key=f"gh_csv_rows_{rel_file}",
            )
            st.dataframe(df.head(n_rows), width="stretch")
        else:
            raw_preview = _read_first_lines(file_path, CSV_RAW_PREVIEW_LINES)
            st.caption(f"Performans için ilk **{CSV_RAW_PREVIEW_LINES}** satır gösteriliyor.")
            st.code(raw_preview, language="text", line_numbers=True)
        return

    if is_image:
        st.image(str(file_path), caption=rel_file)
        return

    if size_bytes > MAX_TEXT_PREVIEW_BYTES:
        st.info(
            f"Dosya boyutu büyük ({size_str}). İlk {CSV_RAW_PREVIEW_LINES} satır gösteriliyor; "
            "tamamı için **İndir** düğmesini kullanabilirsiniz."
        )
        preview = _read_first_lines(file_path, CSV_RAW_PREVIEW_LINES)
        st.code(preview, language=_detect_language(file_path), line_numbers=True)
        return

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        st.info(f"Bu dosya ikili (binary) biçimde ({size_str}). Görüntülemek için indirebilirsiniz.")
        return

    st.code(text, language=_detect_language(file_path), line_numbers=True)


def render_repo_explorer() -> None:
    """GitHub benzeri çevrimdışı kod ve dosya gezgini sekmesini çizer."""
    if "gh_path" not in st.session_state:
        st.session_state["gh_path"] = ""
    if "gh_mode" not in st.session_state:
        st.session_state["gh_mode"] = "explorer"

    all_files = _scan_all_files()
    py_files = _sort_py_files([p for p in all_files if p.suffix.lower() == ".py"])

    _render_header(all_files, py_files)

    left_tree, main_view = st.columns([1.05, 2.95])
    current_path = st.session_state.get("gh_path", "")
    current_mode = st.session_state.get("gh_mode", "explorer")

    with left_tree:
        with st.container(border=True):
            st.markdown("#### 🗂️ Dosya Ağacı")
            search_query = st.text_input(
                "Dosya ara",
                placeholder="🔍 Dosya ara (örn. .py, epias, csv)...",
                label_visibility="collapsed",
                key="gh_search_input",
            ).strip().lower()
            scope = st.radio(
                "Filtre",
                ["Tümü", "Kod & Doküman (.py/.md)"],
                horizontal=True,
                label_visibility="collapsed",
                key="gh_scope_filter",
            )

            only_code_docs = scope != "Tümü"
            if search_query or only_code_docs:
                matched: list[Path] = []
                for path in all_files:
                    rel = _rel_posix(path)
                    if only_code_docs and path.suffix.lower() not in {".py", ".md"}:
                        continue
                    if search_query and search_query not in rel.lower():
                        continue
                    matched.append(path)

                if not matched:
                    st.caption("Eşleşen dosya bulunamadı.")
                else:
                    st.caption(f"{len(matched)} dosya listeleniyor")
                    for path in matched:
                        rel = _rel_posix(path)
                        is_active = current_mode == "explorer" and current_path == rel
                        prefix = "▸ " if is_active else ""
                        st.button(
                            f"{prefix}{_file_icon(path)} {rel}",
                            key=f"gh_search_res_{rel}",
                            on_click=_navigate,
                            args=(rel, "explorer"),
                            type="primary" if is_active else "secondary",
                            width="stretch",
                        )
            else:
                _render_tree_dir(ROOT, current_path if current_mode == "explorer" else "")

    with main_view:
        if current_mode == "all_py":
            _render_all_py_view(py_files)
            return

        target = _resolve_safe(current_path)
        safe_rel = _rel_posix(target)
        _render_breadcrumbs(safe_rel)

        if target.is_dir():
            _render_directory_view(target, safe_rel)
        else:
            _render_file_view(target, safe_rel)
