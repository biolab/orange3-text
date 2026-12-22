"""
ONNX Runtime inference worker.

This file is executed by path (`runpy.run_path`) in a spawned subprocess and
must not import anything from `orangecontrib.text` (or Orange): importing the
package loads PyQt, whose bundled DLLs conflict with onnxruntime's, see
https://www.riverbankcomputing.com/pipermail/pyqt/2025-November/046378.html

The parent passes `conn` (a multiprocessing Connection) and `model_path` in
the script's globals. Protocol: the worker answers ("ready", None) or
("error", message) after loading the model; then, for each received dict of
input arrays, it answers ("ok", first_output) or ("error", message). Receiving
None (or a closed connection) ends the worker.
"""
import os


def _session(model_path):
    # https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime as ort

    options = ort.SessionOptions()
    # Weights are stored as float16 and cast to float32 in the graph; constant
    # folding would materialize float32 copies and double the memory use
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(
        model_path,
        options,
        providers=["CPUExecutionProvider"],
        disabled_optimizers=["ConstantFolding"],
    )


def _error(ex):
    return "error", f"{type(ex).__name__}: {ex}"


def main(conn, model_path):
    try:
        session = _session(model_path)
    except Exception as ex:  # pylint: disable=broad-except
        conn.send(_error(ex))
        return
    conn.send(("ready", None))
    while True:
        try:
            inputs = conn.recv()
        except EOFError:
            break
        if inputs is None:
            break
        try:
            conn.send(("ok", session.run(None, inputs)[0]))
        except Exception as ex:  # pylint: disable=broad-except
            conn.send(_error(ex))


if __name__ == "__orange_text_onnx_worker__":
    main(globals()["conn"], globals()["model_path"])
