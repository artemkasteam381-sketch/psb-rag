"""Прогон сценариев через блоки A–F прототипа. Только локальная проверка пользователем."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
MARK = '<script id="batch" type="application/json">{}</script>'


def choose(args):
    tests = [json.loads(s) for s in (HERE/"questions.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if args.ids:
        wanted = {k.upper() for k in args.ids}
        bad = wanted - {x["scenario"] for x in tests}
        if bad:
            raise ValueError("Укажи коды сценариев S01–S50. Не найдены " + ", ".join(sorted(bad)))
        return [x for x in tests if x["scenario"] in wanted]
    return [x for x in tests if args.all or x["quick"]]


def save_page(target, template, batch):
    # Содержимое ответов загружается как JSON и отображается только в текстовых полях.
    content = json.dumps(batch,ensure_ascii=False).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    page = template.replace(MARK, MARK.replace("{}",content), 1)
    temp = target.with_suffix(".tmp")
    temp.write_text(page,encoding="utf-8")
    os.replace(temp,target)


def create_command(root, folder, cfg):
    # Изолируем в том числе журналы C и D. Пути этих журналов привязаны к папкам блоков.
    work = folder/"blocks"
    for letter in "ABCDEF":
        name = "block "+letter
        target = work/name
        target.mkdir(parents=True)
        for f in (root/name).iterdir():
            if f.is_file() and f.suffix in (".py",".txt",".json"):
                shutil.copyfile(f, target/f.name)
    base = [sys.executable, "-B", str(work/"block F"/"app.py"),"--json"]
    params = {"retriever":str(root/"search_adapter.py")+":retrieve", "model":cfg["ollama_model"],
              "base-url":cfg["ollama_url"],"timeout":cfg["timeout"],"db":folder/"chat.sqlite3",
              "data-dir":folder/"final","e-data-dir":folder/"verification",
              "num-ctx":cfg["generator_num_ctx"],"num-predict":cfg["generator_num_predict"],
              "b-num-ctx":cfg["b_num_ctx"],"judge-num-ctx":cfg["judge_num_ctx"],
              "judge-num-predict":cfg["judge_num_predict"],"top-k":cfg["top_k"],
              "max-fragments":cfg["max_fragments"]}
    for key,value in params.items():
        base.extend(["--"+key,str(value)])
    return base


def ask(base, env, question, conversation):
    cmd=base+["--question",question]
    if conversation:
        cmd += ["--conversation",conversation]
    proc = subprocess.run(cmd,env=env,capture_output=True,encoding="utf-8",errors="replace")
    try:
        report=json.loads(proc.stdout)
    except ValueError:
        raise RuntimeError((proc.stderr.strip() or proc.stdout.strip() or "Не получен отчёт F.")[-2400:])
    if report.get("schema_version")!="block-f-v1" or report.get("demo"):
        raise RuntimeError("Неожиданный отчёт вместо результата F.")
    if conversation and report.get("conversation_id")!=conversation:
        raise RuntimeError("Потеряна связь реплик диалога.")
    state=report["state"]
    answer=report.get("answer") or {}
    status="needs_clarification" if state=="clarification" else answer.get("status",state)
    text=report["text"]
    ok=state in ("ready","clarification") and proc.returncode==0 and bool(report.get("conversation_id"))
    if not ok:
        text+="\n"+str(report.get("e_state",""))+"\n"+"\n".join(map(str,report.get("issues",[])))
        if proc.stderr.strip():
            text+="\n"+proc.stderr[-1200:]
        if report.get("publication",{}).get("state") in ("error","conflict"):
            text+="\n"+str(report["publication"])
            status="publication_error"
    return (dict(fstate=state,status=status,text=text,conversation_id=report.get("conversation_id"),
                 context=[x["id"] for x in report.get("sources",[])],
                 cited=sorted({r["chunk_id"] for cl in answer.get("claims",[]) for r in cl["citations"]}),
                 ok=ok,request_id=report.get("request_id")),report.get("conversation_id") if ok else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    selection=parser.add_mutually_exclusive_group()
    selection.add_argument("--ids",nargs="+",metavar="S01",help="Например S03 S04 S46. Для диалогов выполняются все три хода.")
    selection.add_argument("--all",action="store_true",help="Все 60 реплик. По умолчанию S01–S10.")
    parser.add_argument("--root",type=Path,default=HERE.parent,help="Путь к папке с run_rag.py")
    parser.add_argument("--list",action="store_true",help="Показать выбранные вопросы и выйти")
    parser.add_argument("--profile",choices=["bm25","compact","original"])
    parser.add_argument("--model",help="Имя модели Ollama")
    parser.add_argument("--base-url",help="Адрес твоего сервера Ollama")
    parser.add_argument("--offline",action="store_true",help="Использовать уже загруженные веса поиска")
    args=parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    items=choose(args)
    if args.list:
        for item in items:
            print(item["id"],item["query"])
        return 0
    root=args.root.resolve()
    if not (root/"run_rag.py").is_file():
        raise ValueError("Помести папку rag_tests рядом с run_rag.py или задай --root.")
    template=(HERE/"rag_test_cards.html").read_text(encoding="utf-8")
    if template.count(MARK)!=1:
        raise ValueError("Нужен исходный файл карточек из архива.")
    sys.path.insert(0,str(root))
    from run_rag import ollama
    from search.catalog import Catalog
    from search.settings import load_config
    from search.engine import SearchEngine
    from search.service import serve
    cfg=load_config(root/"rag_config.json",args.profile)
    if args.model:
        cfg["ollama_model"]=args.model
    if args.base_url:
        cfg["ollama_url"]=args.base_url
    if args.offline:
        cfg["search"]["local_files_only"]=True
    catalog=Catalog(cfg["repository"])
    if catalog.summary["documents_sha256"]!=(HERE/"corpus_sha256.txt").read_text(encoding="utf-8").strip():
        print("ПРЕДУПРЕЖДЕНИЕ. Версия documents.json отличается. Проверь эталоны и ID перед оценкой.",file=sys.stderr)
    if not ollama(cfg).check()["installed"]:
        raise ValueError("Нет модели "+cfg["ollama_model"]+". Проверь ollama list и укажи --model.")
    run=datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid4().hex[:6]
    folder=HERE/"runs"/run
    base=create_command(root,folder,cfg)
    batch=dict(run=run,model=cfg["ollama_model"],profile=cfg["profile"],ids=[t["id"] for t in items],rows={},
               corpus_sha256=catalog.summary["documents_sha256"])
    page=folder/"report.html"
    print("Поиск",batch["profile"],"• модель",batch["model"],"• реплик",len(items),flush=True)
    print("Отчёт",page,flush=True)
    save_page(page,template,batch)
    engine=SearchEngine(catalog,cfg["search"])
    engine.warmup()
    conversation=None
    with serve(engine,folder) as url, (folder/"results.jsonl").open("w",encoding="utf-8") as log:
        env=dict(os.environ,PYTHONIOENCODING="utf-8",PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",
                 RAG_SEARCH_URL=url,RAG_SEARCH_TIMEOUT=str(cfg["timeout"]))
        for i,t in enumerate(items,1):
            print(f'[{i}/{len(items)}] {t["id"]}  {t["query"]}',flush=True)
            if t["turn"]==1:
                conversation=None
            try:
                if t["turn"]>1 and not conversation:
                    raise RuntimeError("Предыдущий ход завершился сбоем. Продолжение пропущено.")
                row,conversation=ask(base,env,t["query"],conversation)
            except (OSError,ValueError,RuntimeError) as exc:
                row=dict(fstate="error",status="error",text=str(exc),context=[],cited=[],ok=False)
                conversation=None
            batch["rows"][t["id"]]=row
            log.write(json.dumps(dict(t,**row),ensure_ascii=False)+"\n")
            log.flush()
            save_page(page,template,batch)
            print("  ",row["status"],"" if row["ok"] else row["text"][:260],flush=True)
    n=sum(r["ok"] for r in batch["rows"].values())
    print(f"Получено ответов или уточнений {n} из {len(items)}. Проверь их вручную в",page)
    return 0 if n==len(items) else 1


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (OSError,ValueError,RuntimeError,ImportError) as exc:
        print("Не удалось выполнить проверку.",exc,file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("Прервано. Уже полученные ответы сохранены в каталоге запуска.",file=sys.stderr)
        raise SystemExit(130)
