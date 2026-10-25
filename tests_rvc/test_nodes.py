def main():
    from nodes_rvc_inference import (
        NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS,
        _auto_index_name, _index_options, _voice_options, _base_model_options,
    )
    from nodes_rvc_trainer import _pretrained_options

    expected = {"RVCVoiceLoader", "RVCVoiceBlend", "RVCHubertPitchLoader", "RVCExecute", "RVCAudioSynthesis"}
    assert expected == set(NODE_CLASS_MAPPINGS), NODE_CLASS_MAPPINGS
    assert expected == set(NODE_DISPLAY_NAME_MAPPINGS)

    fake = ["my-vocals.pth", "gangshou\\gangshou.pth", "pretrained_v2\\f0G48k.pth", "pretrained_v2\\D48k.pth"]
    voice = _voice_options(fake)
    assert voice == ["my-vocals.pth", "gangshou\\gangshou.pth"], voice

    fake_idx = ["sub\\m1.index", "sub\\m1.npy", "other.index"]
    assert _index_options(fake_idx) == ["(auto)", "(none)", "sub\\m1.index", "sub\\m1.npy", "other.index"]
    assert _auto_index_name("sub\\m1.pth", fake_idx, prefer_faiss=True) == "sub\\m1.index"
    assert _auto_index_name("sub\\m1.pth", fake_idx, prefer_faiss=False) == "sub\\m1.npy"
    assert _auto_index_name("flat\\m1.pth", fake_idx, prefer_faiss=True) == "sub\\m1.index"
    assert _auto_index_name("other.pth", fake_idx, prefer_faiss=True) is None

    fake_pretrained = [
        "f0G48k.pth", "pretrained_v2\\f0G32k.pth", "D48k.pth", "G48k.pth",
        "pretrained\\f0D40k.pth", "my_voice.pth", "sub\\other.pth", "notes.txt",
    ]
    assert _pretrained_options(fake_pretrained) == [
        "(none)", "f0G48k.pth", "my_voice.pth", "pretrained_v2\\f0G32k.pth", "sub\\other.pth",
    ]

    print("PASS: nodes register and option formatting")


if __name__ == "__main__":
    main()
