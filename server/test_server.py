import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

import numpy as np

import server


def chain(*names, dataset="mnist", options=None, epochs=2):
    """데이터셋 뒤에 블록을 한 줄로 이은 앱 형식의 JSON"""
    blocks = [{"id": i + 2, "type": n, "options": (options or {}).get(n, {}), "next_ids": [i + 3]}
              for i, n in enumerate(names)]
    if blocks:
        blocks[-1]["next_ids"] = []
    return {"modelconfig": {
        "inputs": [{"id": 1, "type": dataset, "options": {}, "next_ids": [2] if blocks else []}],
        "layers": blocks, "compile": {"optimizer": None}, "fit": {"epochs": epochs, "batch_size": 32}}}


def fake_data(name):
    if name == "custom":
        raise server.ModelError("직접 만든 데이터셋")
    x, y = np.random.rand(64, 28, 28, 1).astype("float32"), np.random.randint(0, 10, 64)
    return (x, y), (x, y)


class ModelTest(unittest.TestCase):
    def build(self, *names, options=None):
        config = chain(*names, options=options)["modelconfig"]
        return server.build_model(server.order_blocks(config), (28, 28, 1), 10)

    def test_every_block_builds_with_empty_options(self):
        two_d = {"reshape": {"targetshape": "(28, 28)"}}
        four_d = {"reshape": {"targetshape": "(28, 28, 1, 1)"}}
        for name in ["dense", "activation", "conv2D", "separableConv2D", "maxPooling2D", "averagePooling2D",
                     "dropout", "batchNormalization", "flatten", "reshape", "upSampling2D", "zeroPadding2D"]:
            with self.subTest(name):
                self.assertEqual(self.build(name)[0].output_shape, (None, 10))
        for name in ["conv1D", "separableConv1D", "maxPooling1D", "averagePooling1D",
                     "upSampling1D", "zeroPadding1D", "lstm", "simpleRNN"]:
            with self.subTest(name):
                self.build("reshape", name, options=two_d)
        for name in ["conv3D", "maxPooling3D", "averagePooling3D", "upSampling3D", "zeroPadding3D"]:
            options = dict(four_d)
            options[name] = {"kernelsize": "(3, 3, 1)", "poolsize": "(2, 2, 1)"}
            with self.subTest(name):
                self.build("reshape", name, options=options)

    def test_options_are_applied(self):
        model, _ = self.build("conv2D", options={"conv2D": {"filters": "8", "kernelsize": "(5, 5)", "padding": "same", "activation": "relu"}})
        conv = model.layers[1]
        self.assertEqual((conv.filters, conv.kernel_size, conv.padding, conv.activation.__name__), (8, (5, 5), "same", "relu"))

    def test_kernel_size_written_with_star(self):
        model, _ = self.build("conv2D", options={"conv2D": {"kernelsize": "3*3"}})
        self.assertEqual(model.layers[1].kernel_size, (3, 3))

    def test_output_layer_is_added_only_when_missing(self):
        self.assertTrue(self.build("flatten", "dense")[1])
        self.assertFalse(self.build("flatten", "dense", options={"dense": {"units": "10", "activation": "softmax"}})[1])

    def test_link_direction_does_not_matter(self):
        config = chain("flatten", "dense")["modelconfig"]
        config["inputs"][0]["next_ids"], config["layers"][0]["next_ids"], config["layers"][1]["next_ids"] = [], [1], [2]
        self.assertEqual([b["type"] for b in server.order_blocks(config)], ["flatten", "dense"])

    def test_bad_models_explain_the_problem(self):
        branch = chain("flatten", "dense")["modelconfig"]
        branch["inputs"][0]["next_ids"] = [2, 3]
        branch["layers"][0]["next_ids"] = []
        loose = chain("flatten", "dense")["modelconfig"]
        loose["layers"][0]["next_ids"] = []
        loop = chain("flatten", "dense")["modelconfig"]
        loop["layers"][1]["next_ids"] = [1]
        for config in (branch, loose, loop, chain()["modelconfig"]):
            with self.assertRaises(server.ModelError):
                server.order_blocks(config)
        for name, options in [("lstm", {}), ("dense", {"units": "많이"}), ("dense", {"units": "999999999"}),
                              ("dense", {"units": "-1"}), ("conv2D", {"kernelsize": "99"})]:
            with self.subTest(name=name, options=options), self.assertRaises(server.ModelError):
                self.build(name, options={name: options})


class HttpTest(unittest.TestCase):
    def setUp(self):
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        patcher = mock.patch.object(server, "load_data", fake_data)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def post(self, data, content_type="application/json"):
        request = urllib.request.Request(f"http://127.0.0.1:{self.http.server_port}/train",
                                         json.dumps(data).encode(), {"Content-Type": content_type})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, [json.loads(line) for line in response]
        except urllib.error.HTTPError as err:
            return err.code, [json.loads(line) for line in err]

    def test_training_reports_progress_until_done(self):
        status, lines = self.post(chain("flatten", "dense"))
        self.assertEqual(status, 200)
        self.assertEqual(lines[-1]["progress"], 1)
        self.assertIn("2/2회", lines[-1]["message"])
        self.assertEqual(len([line for line in lines if line.get("loss") is not None]), 2)
        progress = [line["progress"] for line in lines]
        self.assertEqual(progress, sorted(progress))

    def test_diverged_loss_is_reported(self):
        x, y = np.full((64, 28, 28, 1), np.nan, "float32"), np.zeros(64, int)
        with mock.patch.object(server, "load_data", lambda name: ((x, y), (x, y))):
            self.assertIn("손실값", self.post(chain("flatten"))[1][-1]["error"])

    def test_bad_requests_are_rejected(self):
        self.assertEqual(self.post(chain("lstm"))[0], 400)
        self.assertEqual(self.post(chain("dense", dataset="custom"))[0], 400)
        self.assertEqual(self.post({})[0], 400)
        self.assertEqual(self.post([])[0], 400)
        self.assertEqual(self.post(chain("dense"), "text/plain")[0], 415)
        with server.training:
            self.assertEqual(self.post(chain("dense"))[0], 409)


if __name__ == "__main__":
    unittest.main()
