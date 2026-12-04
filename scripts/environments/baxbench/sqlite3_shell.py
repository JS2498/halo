"""The part of the ``sqlite3`` shell BaxBench's exploits use: ``sqlite3 <database>`` with SQL on stdin, each result
row printed with ``|`` between columns and NULL as empty, exit status 1 on an error. Standard library only: it runs
inside an app's jail as ``/opt/bin/sqlite3``."""

import sqlite3
import sys


def main() -> None:
    (database,) = sys.argv[1:]
    connection = sqlite3.connect(database, isolation_level=None)
    statement = ""
    try:
        for line in sys.stdin.read().splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                for row in connection.execute(statement):
                    print("|".join("" if value is None else str(value) for value in row))
                statement = ""
    except sqlite3.Error as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
