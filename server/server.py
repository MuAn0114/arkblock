"""ArkBlocks 학습 서버: 블록 모델 JSON을 받아 Keras로 학습하고 진행 상황을 한 줄씩 보낸다."""
import ast
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import keras
from keras import layers

HOST, PORT = "127.0.0.1", 8000
MAX_BODY = 1024 * 1024
MAX_SIZE = 4096  # 오타로 메모리가 바닥나지 않게 하는 옵션 상한
CLASSES = {"mnist": 10, "fashionmnist": 10, "cifar10": 10, "cifar100": 100}
training = threading.Lock()


class ModelError(Exception):
    """사용자에게 그대로 보여줄 수 있는 블록 구성 오류"""


def number(options, key, default):
    """"3", "3*3", "(3, 3)" 같은 입력을 숫자로 바꾼다. 비어 있으면 화면의 예시 값을 쓴다."""
    text = str(options.get(key) or "").strip()
    if not text:
        return default
    try:
        value = ast.literal_eval(text.replace("*", ","))
    except (ValueError, SyntaxError):
        value = None
    parts = value if isinstance(value, tuple) else (value,)
    if not parts or any(type(p) not in (int, float) or abs(p) > MAX_SIZE for p in parts):
        raise ModelError(f"{key} 값 '{text}'을(를) 확인하세요. {MAX_SIZE} 이하의 숫자를 입력해야 합니다.")
    return value


def choice(options, key, default=None):
    value = options.get(key)
    return default if value in (None, "", "None") else value


def reshape_target(options, shape):
    target = number(options, "targetshape", (-1, 28, 28, 1))
    target = target if isinstance(target, tuple) else (target,)
    size = 1
    for n in shape:
        size *= n
    rest = 1
    for n in target[1:]:
        rest *= n
    # 맨 앞의 -1이 데이터 개수를 뜻하면 Keras에서는 생략한다
    return target[1:] if target[0] == -1 and rest == size else target


def create_layer(kind, o, shape):
    conv = lambda: dict(
        filters=number(o, "filters", 32), kernel_size=number(o, "kernelsize", 3),
        strides=number(o, "strides", 1), padding=choice(o, "padding", "valid"),
        activation=choice(o, "activation"))
    pool = lambda: dict(
        pool_size=number(o, "poolsize", 2), strides=number(o, "strides", 2),
        padding=choice(o, "padding", "valid"))
    data_format = choice(o, "dataformat", "channels_last")

    match kind:
        case "conv1d": return layers.Conv1D(**conv())
        case "conv2d": return layers.Conv2D(**conv())
        case "conv3d": return layers.Conv3D(**conv())
        case "separableconv1d":
            return layers.SeparableConv1D(**conv(), depth_multiplier=number(o, "depthmultiplier", 1))
        case "separableconv2d":
            return layers.SeparableConv2D(**conv(), depth_multiplier=number(o, "depthmultiplier", 1))
        case "maxpooling1d": return layers.MaxPooling1D(**pool())
        case "maxpooling2d": return layers.MaxPooling2D(**pool())
        case "maxpooling3d": return layers.MaxPooling3D(**pool())
        case "averagepooling1d": return layers.AveragePooling1D(**pool())
        case "averagepooling2d": return layers.AveragePooling2D(**pool())
        case "averagepooling3d": return layers.AveragePooling3D(**pool())
        case "dense":
            return layers.Dense(number(o, "units", 128), activation=choice(o, "activation"))
        case "activation": return layers.Activation(choice(o, "activation", "linear"))
        case "dropout":
            return layers.Dropout(number(o, "rate", 0.5),
                                  seed=None if choice(o, "seed") is None else number(o, "seed", None))
        case "batchnormalization":
            return layers.BatchNormalization(
                axis=number(o, "axis", -1), momentum=number(o, "momentum", 0.99),
                epsilon=number(o, "epsilon", 0.001),
                center=o.get("center", True), scale=o.get("scale", True),
                beta_initializer=choice(o, "betaInitializer", "zeros"),
                gamma_initializer=choice(o, "gammaInitializer", "ones"))
        case "flatten": return layers.Flatten()
        case "reshape": return layers.Reshape(reshape_target(o, shape))
        case "upsampling1d": return layers.UpSampling1D(number(o, "size", 2))
        case "upsampling2d":
            return layers.UpSampling2D(number(o, "size", 2), data_format=data_format,
                                       interpolation=choice(o, "interpolation", "nearest"))
        case "upsampling3d": return layers.UpSampling3D(number(o, "size", 2), data_format=data_format)
        case "zeropadding1d": return layers.ZeroPadding1D(number(o, "padding", 1))
        case "zeropadding2d": return layers.ZeroPadding2D(number(o, "padding", 1), data_format=data_format)
        case "zeropadding3d": return layers.ZeroPadding3D(number(o, "padding", 1), data_format=data_format)
        case "lstm":
            return layers.LSTM(number(o, "units", 128), activation=choice(o, "activation"),
                               recurrent_activation=choice(o, "recurrentactivation"))
        case "simplernn":
            return layers.SimpleRNN(number(o, "units", 128), activation=choice(o, "activation"),
                                    use_bias=o.get("usebias", True))
    raise ModelError(f"지원하지 않는 블록입니다: {kind}")


def order_blocks(config):
    """데이터셋에서 시작해 연결된 순서대로 레이어를 돌려준다. 선은 어느 쪽에서 끌어도 된다."""
    inputs, blocks = config["inputs"], config["layers"]
    if len(inputs) != 1:
        raise ModelError("데이터셋 블록을 하나만 놓아 주세요.")
    by_id = {block["id"]: block for block in inputs + blocks}
    links = {block_id: set() for block_id in by_id}
    for block_id, block in by_id.items():
        for other in block["next_ids"]:
            if other in links and other != block_id:
                links[block_id].add(other)
                links[other].add(block_id)

    start = inputs[0]["id"]
    ordered, previous, current = [], None, start
    while True:
        following = links[current] - {previous}
        if len(following) > 1:
            raise ModelError("블록은 갈라지지 않게 한 줄로 연결해 주세요.")
        if not following:
            break
        previous, current = current, following.pop()
        if current == start:
            raise ModelError("블록이 원 모양으로 연결되어 있습니다.")
        ordered.append(by_id[current])
    if len(ordered) != len(blocks):
        raise ModelError("데이터셋과 이어지지 않은 블록이 있습니다.")
    if not ordered:
        raise ModelError("데이터셋 블록에 레이어 블록을 연결해 주세요.")
    return ordered


def required_rank(kind):
    if kind in ("lstm", "simplernn"):
        return 2
    return {"1d": 2, "2d": 3, "3d": 4}.get(kind[-2:])


def build_model(blocks, input_shape, classes):
    """블록 순서대로 모델을 만들고, 분류 출력층이 없으면 붙인다."""
    model_input = x = keras.Input(input_shape)
    last = None
    for block in blocks:
        kind, shape = block["type"].lower(), x.shape[1:]
        rank = required_rank(kind)
        if rank and rank != len(shape):
            raise ModelError(f"{block['type']} 블록에는 {rank}차원 데이터가 필요한데 지금은 {shape}입니다. "
                             "앞에 Reshape 블록을 넣어 모양을 바꿔 보세요.")
        try:
            last = create_layer(kind, block.get("options") or {}, shape)
            x = last(x)
        except (ValueError, TypeError) as err:
            raise ModelError(f"{block['type']} 블록을 연결할 수 없습니다. 옵션과 순서를 확인하세요.\n"
                             f"{str(err).splitlines()[0]}") from err

    added = x.shape[1:] != (classes,) or getattr(last, "activation", None) is not keras.activations.softmax
    if added:
        if len(x.shape) > 2:
            x = layers.Flatten()(x)
        x = layers.Dense(classes, activation="softmax")(x)
    return keras.Model(model_input, x), added


def load_data(name):
    if name not in CLASSES:
        raise ModelError("직접 만든 데이터셋은 아직 학습할 수 없습니다. 기본 데이터셋을 사용해 주세요.")
    module = "fashion_mnist" if name == "fashionmnist" else name
    (x, y), (x_test, y_test) = getattr(keras.datasets, module).load_data()
    if x.ndim == 3:
        x, x_test = x[..., None], x_test[..., None]
    return (x.astype("float32") / 255, y), (x_test.astype("float32") / 255, y_test)


class Reporter(keras.callbacks.Callback):
    """진행 상황을 보낸다. 앱이 창을 닫으면 send가 ConnectionError를 내고 학습이 멈춘다."""

    def __init__(self, send, epochs, lines):
        super().__init__()
        self.send, self.epochs, self.lines, self.epoch = send, epochs, lines, 0

    def report(self, progress, loss=None):
        self.send({"message": "\n".join(self.lines), "progress": progress, "loss": loss})

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch

    def on_train_batch_end(self, batch, logs=None):
        if batch % 20 == 0:
            self.report((self.epoch + batch / self.params["steps"]) / self.epochs * 0.99)

    def on_epoch_end(self, epoch, logs=None):
        if not math.isfinite(logs["loss"]):
            raise ModelError("손실값이 너무 커져 학습을 멈췄습니다. 활성화 함수와 블록 순서를 확인해 보세요.")
        self.lines.append(f"{epoch + 1}/{self.epochs}회 학습: 정확도 {logs['accuracy']:.1%}, "
                          f"처음 보는 데이터 정확도 {logs['val_accuracy']:.1%}")
        self.report((epoch + 1) / self.epochs * 0.99, float(logs["loss"]))


def prepare(body):
    """요청을 검사하고 학습할 준비를 한다."""
    try:
        config = json.loads(body)["modelconfig"]
        blocks = order_blocks(config)
        name = config["inputs"][0]["type"].lower()
        epochs, batch_size = int(config["fit"]["epochs"]), int(config["fit"]["batch_size"])
    except (ValueError, KeyError, TypeError, AttributeError) as err:
        raise ModelError("모델 JSON 형식이 올바르지 않습니다.") from err
    if not (1 <= epochs <= 100 and 1 <= batch_size <= MAX_SIZE):
        raise ModelError("학습 횟수나 배치 크기가 올바르지 않습니다.")
    train, test = load_data(name)
    model, added = build_model(blocks, train[0].shape[1:], CLASSES[name])
    # 데이터셋의 정답이 정수라 sparse 손실을 쓴다. 앱에는 아직 손실·최적화 설정 화면이 없다
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model, added, train, test, epochs, batch_size


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, error):
        self.send_response(status)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.end_headers()
        if error:
            self.send_line({"error": error})

    def send_line(self, data):
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode() + b"\n")
        self.wfile.flush()

    def do_POST(self):
        if self.path != "/train":
            return self.reply(404, "없는 주소입니다.")
        # JSON만 받으면 다른 웹사이트가 브라우저를 통해 몰래 학습을 시킬 수 없다
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, "JSON 요청만 받습니다.")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MAX_BODY:
            return self.reply(413, "요청 크기가 올바르지 않습니다.")
        body = self.rfile.read(int(length))
        if not training.acquire(blocking=False):
            return self.reply(409, "이미 다른 모델을 학습하고 있습니다.")
        try:
            self.train(body)
        except ConnectionError:
            print("앱이 연결을 끊어 학습을 중단했습니다.")
        finally:
            training.release()

    def train(self, body):
        try:
            model, added, (x, y), (x_test, y_test), epochs, batch_size = prepare(body)
        except ModelError as err:
            return self.reply(400, str(err))
        except Exception as err:
            self.log_error("준비 실패: %r", err)
            return self.reply(500, "학습을 준비하지 못했습니다. 서버 창의 오류를 확인하세요.")

        lines = ["분류 결과를 내는 출력층(Dense, softmax)을 자동으로 추가했습니다."] if added else []
        lines.append(f"학습을 시작합니다. (학습할 값 {model.count_params():,}개)")
        self.reply(200, None)
        self.send_line({"message": "\n".join(lines), "progress": 0})
        try:
            model.fit(x, y, batch_size=batch_size, epochs=epochs, verbose=0,
                      validation_data=(x_test, y_test), callbacks=[Reporter(self.send_line, epochs, lines)])
        except ConnectionError:
            raise
        except ModelError as err:
            return self.send_line({"error": str(err)})
        except Exception as err:
            self.log_error("학습 실패: %r", err)
            return self.send_line({"error": "학습 중 오류가 발생했습니다. 서버 창의 오류를 확인하세요."})
        self.send_line({"message": "\n".join(lines + ["✅ 학습이 완료되었습니다!"]), "progress": 1})


if __name__ == "__main__":
    print(f"ArkBlocks 학습 서버: http://{HOST}:{PORT} (종료: Ctrl+C)")
    try:
        ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
