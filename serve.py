"""Start the placement tool, then open http://127.0.0.1:8000 (Ctrl+C stops it)"""

import uvicorn

from server import localdb

if __name__ == "__main__":
    started = localdb.start()
    try:
        uvicorn.run("server.app:create_app", factory=True, host="127.0.0.1", port=8000)
    finally:
        if started:
            localdb.stop()
