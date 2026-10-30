"""Command-line interface for cp-algorithms."""
import argparse
import sys

from . import catalog


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cp-algorithms", description="Tested algorithms library for competitive programming.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="list algorithms")
    ls.add_argument("-c", "--category")
    sh = sub.add_parser("show", help="documentation of one algorithm")
    sh.add_argument("name")
    ex = sub.add_parser("export", help="self-contained source to paste into a submission")
    ex.add_argument("name")
    ex.add_argument("-o", "--output")
    b = sub.add_parser("bench", help="time an algorithm on random inputs")
    b.add_argument("name", nargs="?", help="algorithm (default: all benchmarks)")
    b.add_argument("-n", "--sizes", default="1000,10000,100000")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "list":
            cat = None
            for name, obj, category, cx in sorted(catalog.ENTRIES, key=lambda e: (e[2], e[0].lower())):
                if args.category and args.category.lower() not in category:
                    continue
                if category != cat:
                    print("\n%s" % category.upper())
                    cat = category
                print("  %-26s %-34s %s" % (name, cx, catalog.summary(obj)[:60]))
        elif args.cmd == "show":
            import inspect
            name, obj, category, cx = catalog.find(args.name)
            sig = ""
            try:
                sig = str(inspect.signature(obj))
            except (TypeError, ValueError):
                pass
            print("%s%s  [%s, %s]\n" % (name, sig, category, cx))
            print(inspect.getdoc(obj) or "(no documentation)")
        elif args.cmd == "export":
            src = catalog.source(args.name)
            if args.output:
                with open(args.output, "w", encoding="utf-8") as fh:
                    fh.write(src)
                print("wrote %s" % args.output)
            else:
                sys.stdout.write(src)
        else:
            sizes = [int(x) for x in args.sizes.split(",")]
            for name in [args.name] if args.name else catalog.BENCHMARKS:
                times = catalog.benchmark(name, sizes)
                print("%-20s %s" % (name, "  ".join("n=%d: %.3fs" % t for t in times)))
    except KeyError as exc:
        print("error: %s" % exc.args[0], file=sys.stderr)
        return 1
    return 0
