"""Command line entry: python -m shakermaker <tool> ...

  profile list <file.smprof.h5>                     the runs of a profiler record
  profile show <file.smprof.h5> [run]               the phase tree of one run (the last by default)
  profile diff <a.smprof.h5> <b.smprof.h5> [ra rb]  two runs stage by stage
"""

import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "profile":
        from shakermaker.profiler import main as profile_main
        return profile_main(argv[1:])
    print(__doc__.strip())
    return 0 if not argv else 2


if __name__ == "__main__":
    sys.exit(main())
