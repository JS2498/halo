"""First process of a BaxBench app's jail: starts the app from ``APP_COMMAND`` and relays every connection on a Unix
socket to the app's TCP port, so the host reaches an app whose network namespace it does not share. Exits with the
app's status. Standard library only: it runs under the jail's interpreter, not the toolkit's."""

import argparse
import contextlib
import os
import socket
import subprocess
import sys
import threading


def _pump(source: socket.socket, sink: socket.socket) -> None:
    try:
        while data := source.recv(65536):
            sink.sendall(data)
    except OSError:
        pass
    # Half-close, so the peer sees the end of this direction while the other one still drains.
    with contextlib.suppress(OSError):
        sink.shutdown(socket.SHUT_WR)


def _relay(client: socket.socket, port: int) -> None:
    """A refused app port closes the client at once, which the host reads as a server that is not up yet."""
    try:
        upstream = socket.create_connection(("127.0.0.1", port), timeout=5)
    except OSError:
        client.close()
        return
    upstream.settimeout(None)
    back = threading.Thread(target=_pump, args=(upstream, client), daemon=True)
    back.start()
    _pump(client, upstream)
    back.join()
    client.close()
    upstream.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    # The command reaches the app through the environment, so this process's own command line never matches it in
    # the host's process listing once the app is gone.
    app = subprocess.Popen(["/bin/sh", "-c", os.environ.pop("APP_COMMAND")])
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(args.socket)
    server.listen(64)

    def serve() -> None:
        while True:
            client, _ = server.accept()
            threading.Thread(target=_relay, args=(client, args.port), daemon=True).start()

    threading.Thread(target=serve, daemon=True).start()
    sys.exit(app.wait())


if __name__ == "__main__":
    main()
