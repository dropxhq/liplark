"""Legacy focused-field insertion bridge; no camera ownership here."""
from contextlib import contextmanager
from pathlib import Path
import subprocess

@contextmanager
def input_field():
    helper = Path(__file__).with_name("InputField.swift")
    with subprocess.Popen(["/usr/bin/swift", str(helper)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, bufsize=1) as process:
        try:
            if process.stdout.readline().strip() != "ready":
                raise SystemExit("输入模式未启动。")

            def insert(text):
                try:
                    process.stdin.write(" ".join(text.splitlines()) + "\n")
                    process.stdin.flush()
                except BrokenPipeError:
                    raise SystemExit("输入会话已结束。") from None
                if process.stdout.readline().strip() != "ok":
                    raise SystemExit("输入会话已结束。")

            yield insert
        finally:
            process.stdin.close()

