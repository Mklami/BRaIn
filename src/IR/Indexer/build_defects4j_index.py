"""
Fill the 'defects4j' Elasticsearch index with source code from every buggy
Defects4J version listed in Data/Refined_Defects4J.json.

For each bug (e.g. bug_id=Chart-1, project=Chart, version=1b):
  1. If --checkouts is given and <checkouts>/Chart-1_buggy exists, index it
     directly. That folder is only read, never changed or deleted.
  2. Otherwise run  defects4j checkout -p Chart -v 1b -w <workdir>/Chart_1b,
     index it, then delete that temporary checkout.

Every .java file is indexed with file_url = its path relative to the checkout
(e.g. 'source/org/jfree/chart/plot/XYPlot.java').

Resumable: versions that already have documents in the index are skipped,
so you can rerun it after a crash or time limit.

Prerequisites:
  - Elasticsearch running, and the empty index created with Index_Creator.py
  - The `defects4j` command on PATH (only needed for bugs without a checkout)

Usage (from the BRaIn folder):
  PYTHONPATH=src python src/IR/Indexer/build_defects4j_index.py \
      --checkouts ~/defects4j/checkouts --workdir ~/d4j_tmp
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo_root / "src"))

from tqdm import tqdm
from IR.Indexer.Indexer import Indexer


def already_indexed(indexer, project, sub_project, version):
    query = {"bool": {"filter": [
        {"term": {"project": project}},
        {"term": {"sub_project": sub_project}},
        {"term": {"version": version}},
    ]}}
    return indexer.es_client.count(index=indexer.index_name, query=query)["count"] > 0


def index_folder(indexer, folder, project, sub_project, version):
    n_files = 0
    for path in folder.rglob("*.java"):
        if not path.is_file():
            continue
        source_code = path.read_text(encoding="utf-8", errors="ignore")
        file_url = path.relative_to(folder).as_posix()
        indexer.bulk_index(project, sub_project, version, source_code, file_url)
        n_files += 1
    indexer.refresh()  # flush this version so the resume check sees it
    return n_files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(repo_root / "Data" / "Refined_Defects4J.json"))
    parser.add_argument("--checkouts", help="Folder with existing <bug_id>_buggy checkouts (read-only)")
    parser.add_argument("--workdir", required=True, help="Empty scratch folder for temporary checkouts")
    args = parser.parse_args()

    checkouts = Path(args.checkouts).expanduser() if args.checkouts else None
    workdir = Path(args.workdir).expanduser()
    if checkouts and workdir.resolve() == checkouts.resolve():
        sys.exit("ERROR: --workdir must be a different folder from --checkouts.")
    workdir.mkdir(parents=True, exist_ok=True)

    bugs = json.load(open(args.data))
    seen, todo = set(), []
    for b in bugs:
        key = (b["project"], b["sub_project"], b["version"])
        if key not in seen:
            seen.add(key)
            todo.append((b["bug_id"], *key))
    print(f"{len(todo)} versions to index")

    indexer = Indexer()
    failed, from_existing, from_d4j = [], 0, 0

    for bug_id, project, sub_project, version in tqdm(todo, desc="Versions"):
        if already_indexed(indexer, project, sub_project, version):
            continue

        existing = checkouts / f"{bug_id}_buggy" if checkouts else None
        if existing and existing.is_dir():
            n = index_folder(indexer, existing, project, sub_project, version)
            from_existing += 1
            tqdm.write(f"{bug_id}: {n} files (existing checkout)")
            continue

        if shutil.which("defects4j") is None:
            tqdm.write(f"{bug_id}: no checkout found and 'defects4j' is not on PATH")
            failed.append(bug_id)
            continue

        temp = workdir / f"{project}_{version}"
        if temp.exists():
            # Never delete a folder this script didn't create.
            tqdm.write(f"{bug_id}: {temp} already exists; remove it yourself or use an empty --workdir")
            failed.append(bug_id)
            continue
        result = subprocess.run(
            ["defects4j", "checkout", "-p", project, "-v", version, "-w", str(temp)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            tqdm.write(f"{bug_id}: checkout failed:\n{result.stderr[-500:]}")
            shutil.rmtree(temp, ignore_errors=True)  # partial checkout we just made
            failed.append(bug_id)
            continue
        n = index_folder(indexer, temp, project, sub_project, version)
        shutil.rmtree(temp, ignore_errors=True)
        from_d4j += 1
        tqdm.write(f"{bug_id}: {n} files (fresh checkout)")

    total = indexer.es_client.count(index=indexer.index_name)["count"]
    print(f"\nDone. Indexed {from_existing} from existing checkouts, {from_d4j} from fresh checkouts.")
    print(f"Index '{indexer.index_name}' now has {total} documents.")
    if failed:
        print(f"{len(failed)} versions failed (rerun to retry): {', '.join(failed)}")


if __name__ == "__main__":
    main()
