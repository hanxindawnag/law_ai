import argparse
import uvicorn
from lawpilot.services.api import build_app

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    app = build_app(args.ckpt)
    uvicorn.run(app, host=args.host, port=args.port)

if __name__ == "__main__":
    main()
