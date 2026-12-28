# 列出常用命令
default:
    @just --list

# 首次准备本地识别环境（含模型下载）
setup: deps model

# 按锁文件同步 Python 依赖
deps:
    uv sync --locked

# 准备普通话视觉识别权重
model:
    ./setup-model.sh

# 编译并验证原生输入法签名
build:
    ./scripts/build-macos.sh ime

# 编译、安装、注册并启用当前用户的原生输入法
install:
    ./scripts/install-ime.sh

# 检查已安装输入法的签名、启用和选中状态
status:
    codesign --verify --strict "$HOME/Library/Input Methods/LipLarkIME.app"
    xcrun swift scripts/register-ime.swift "$HOME/Library/Input Methods/LipLarkIME.app" --verify

# 结束旧进程，重新选择默鸣时由系统启动
restart:
    @pkill -TERM -u "$(id -u)" -x LipLarkIME || [ "$?" -eq 1 ]
    @echo '请在系统输入法菜单中重新选择「默鸣唇语」。'

# 日常更新（先切换至其他输入法）
dev: install restart

# 运行全部本地测试，无需摄像头或模型
test: test-session test-ime test-python

# 测试 Swift 候选与会话状态
test-session:
    mkdir -p artifacts
    xcrun swiftc apps/macos/LipLark/Session.swift tests/main.swift -o artifacts/session-test
    artifacts/session-test

# 测试原生输入法和模拟客户端
test-ime:
    ./scripts/test-ime.sh

# 运行 Python 测试
test-python:
    uv run --locked python -m unittest discover -s tests -p 'test_*.py'
