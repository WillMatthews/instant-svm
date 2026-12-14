"""Reconstruct calibration inputs for an exploratory checkpoint after the main study."""

from experiments.v5_eval import (
    CK,
    embed,
    index,
    load_file,
    predict,
    rows,
    save_calibration,
    student,
    suites_for_run,
)


def main():
    tasks = suites_for_run(skip_genre=True)["cal"]
    texts = {t["positives"][0]: i for i, t in enumerate(rows("data/background.jsonl"))}
    assert len(texts) == 256
    indexed = index(tasks, texts)
    vectors = embed(list(texts))
    net = student().eval()
    net.load_state_dict(load_file(CK / "v5_rank3200.safetensors", device="cuda"))
    cal = predict(net, tasks, indexed, vectors, vectors[:256])
    save_calibration(CK / "v5_rank3200_calibration.npz", cal, vectors[:256])


if __name__ == "__main__":
    main()
